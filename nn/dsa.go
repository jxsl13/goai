package nn

import (
	"fmt"
	"math"
	"sort"

	"github.com/jxsl13/goai/tensor"
)

// DSAAttention computes DeepSeek Sparse Attention (DeepSeek-V3.2, §T558): a
// LIGHTNING INDEXER — a small, separate scoring head set — ranks every past
// token per query,
//
//	I(i,j) = Σ_h w_h · ReLU( ⟨qIdx_i,h , kIdx_j,h⟩ )
//
// the top-k tokens by I (the query itself always included) are selected, and
// ordinary causal softmax attention over q,k,v runs on the selected tokens
// only — O(n·k) attention after the O(n²) (but tiny-dim, FP8-cheap in the
// paper) indexer pass. qIdx/kIdx are [seq, idxHeads·idxDim], w is [idxHeads]
// (the paper trains the indexer to mimic dense attention; here it is an input
// — the MECHANICS are what this utility pins). topK ≥ seq degenerates to full
// causal attention. Host f64 analysis utility (MoBA/NSA mold). scale 0 → 1/√dk.
func DSAAttention(q, k, v, qIdx, kIdx *tensor.Tensor, w []float64, heads, topK int, scale float64) (*tensor.Tensor, error) {
	if q.Ndim() != 2 || !k.Shape().Equal(q.Shape()) || !v.Shape().Equal(q.Shape()) {
		return nil, fmt.Errorf("nn: DSAAttention wants equal rank-2 q,k,v")
	}
	seq, dm := q.Shape()[0], q.Shape()[1]
	if qIdx.Ndim() != 2 || !kIdx.Shape().Equal(qIdx.Shape()) || qIdx.Shape()[0] != seq {
		return nil, fmt.Errorf("nn: DSAAttention indexer shapes %v/%v want [seq=%d, idxHeads·idxDim]", qIdx.Shape(), kIdx.Shape(), seq)
	}
	idxHeads := len(w)
	if idxHeads == 0 || qIdx.Shape()[1]%idxHeads != 0 {
		return nil, fmt.Errorf("nn: DSAAttention indexer width %d not divisible by %d weights", qIdx.Shape()[1], idxHeads)
	}
	if heads <= 0 || dm%heads != 0 || topK <= 0 {
		return nil, fmt.Errorf("nn: DSAAttention bad geometry")
	}
	idxDim := qIdx.Shape()[1] / idxHeads
	dk := dm / heads
	if scale == 0 {
		scale = 1 / math.Sqrt(float64(dk))
	}
	out := tensor.New(q.Dtype(), q.Shape())
	if seq == 0 {
		return out, nil
	}
	queries := dsaRows(q)
	var queryIndex, keyIndex []float64
	// The mask is known before scoring when it contains only self or the whole prefix.
	needsRanking := topK > 1 && topK < seq
	if needsRanking {
		queryIndex, keyIndex = dsaRows(qIdx), dsaRows(kIdx)
	}
	type ranked struct {
		j int
		s float64
	}
	idxWidth := qIdx.Shape()[1]
	parallelRows(seq, seq*dm, func(lo, hi int) {
		scores := make([]float64, seq)
		var rank []ranked
		var selectedAt []int
		if needsRanking && hi > topK {
			rank = make([]ranked, hi)
			selectedAt = make([]int, hi)
		}
		for i := lo; i < hi; i++ {
			var keep func(int) bool
			switch {
			case i < topK:
				keep = func(int) bool { return true }
			case topK == 1:
				keep = func(j int) bool { return j == i }
			default:
				qrow := queryIndex[i*idxWidth:][:idxWidth]
				candidates := rank[:i+1]
				for j := range candidates {
					krow := keyIndex[j*idxWidth:][:idxWidth]
					var score float64
					for h, weight := range w {
						base := h * idxDim
						var dot float64
						for d := range idxDim {
							dot += qrow[base+d] * krow[base+d]
						}
						if dot > 0 {
							score += weight * dot
						}
					}
					candidates[j] = ranked{j, score}
				}
				sort.Slice(candidates, func(a, b int) bool { return candidates[a].s > candidates[b].s })
				selectedAt[i] = i // the query itself always has a place
				remaining := topK - 1
				for _, candidate := range candidates {
					if candidate.j == i {
						continue
					}
					selectedAt[candidate.j] = i
					remaining--
					if remaining == 0 {
						break
					}
				}
				keep = func(j int) bool { return selectedAt[j] == i }
			}
			for h := range heads {
				off := h * dk
				row := queries[i*dm+off:][:dk]
				attendMask(row, k, v, out, i, off, dk, scale, scores, keep)
			}
		}
	})
	return out, nil
}

// dsaRows provides contiguous rows in the precision used by the indexer.
// Contiguous F64 views already expose these values at their logical offset.
func dsaRows(t *tensor.Tensor) []float64 {
	if row := flatF64(t); row != nil {
		return row
	}
	return t.Cast(tensor.F64).Storage().F64()
}
