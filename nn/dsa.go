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
	var selected dsaProjectSelected
	// Packing is useful when at least half the query rows can omit half
	// or more of their prefix. Small or dense problems use the mask directly.
	if seq >= 32 && topK <= seq/4 {
		if k.Dtype() != tensor.F64 && v.Dtype() != tensor.F64 {
			selected = dsaSelectedRows(dsaF32Rows(k), dsaF32Rows(v), dm, scale)
		} else {
			selected = dsaSelectedRows(dsaRows(k), dsaRows(v), dm, scale)
		}
	}
	type ranked struct {
		j int
		s float64
	}
	idxWidth := qIdx.Shape()[1]
	parallelRows(seq, seq*dm, func(lo, hi int) {
		scores := make([]float64, seq)
		var rank []ranked
		var selectedAt, positions []int
		var result []float64
		if needsRanking && hi > topK {
			rank = make([]ranked, hi)
			selectedAt = make([]int, hi)
		}
		if selected != nil && (topK == 1 || topK <= hi/2) {
			positions = make([]int, 0, topK)
			result = make([]float64, dk)
		}

		for i := lo; i < hi; i++ {
			var keep func(int) bool
			sparse := positions != nil && (topK == 1 || topK <= (i+1)/2)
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
			if sparse {
				positions = positions[:0]
				if topK == 1 {
					positions = append(positions, i)
				} else {
					for j, last := range selectedAt[:i+1] {
						if last == i {
							positions = append(positions, j)
						}
					}
				}
			}
			for h := range heads {
				off := h * dk
				row := queries[i*dm+off:][:dk]
				if sparse && selected(row, positions, off, scores, result) {
					for j, value := range result {
						out.SetF64(value, i, off+j)
					}
				} else {
					attendMask(row, k, v, out, i, off, dk, scale, scores, keep)
				}
			}
		}
	})
	return out, nil
}

type dsaProjectSelected func(query []float64, positions []int, off int, scores, result []float64) bool

// Masked nonfinite values can affect even a zero-weight product. Keep those
// inputs on attendMask. For finite values only the selected rows contribute.
func dsaSelectedRows[T float32 | float64](keys, values []T, width int, scale float64) dsaProjectSelected {
	for _, value := range values {
		v := float64(value)
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil
		}
	}
	return func(query []float64, positions []int, off int, scores, result []float64) bool {
		maximum := math.Inf(-1)
		for i, pos := range positions {
			key := keys[pos*width+off:][:len(query)]
			var dot float64
			for j, q := range query {
				dot += q * float64(key[j])
			}
			score := dot * scale
			scores[i] = score
			if score > maximum {
				maximum = score
			}
		}
		var sum float64
		for i := range positions {
			if math.IsInf(scores[i], -1) {
				scores[i] = 0
				continue
			}
			scores[i] = math.Exp(scores[i] - maximum)
			sum += scores[i]
		}
		clear(result)
		if !(sum > 0) {
			return true
		}
		for i, pos := range positions {
			prob := scores[i] / sum
			row := values[pos*width+off:][:len(query)]
			for j, v := range row {
				result[j] += prob * float64(v)
			}
		}
		// A zero-weight term omitted between selected positions can turn a
		// negative zero into positive zero. Replay that rare head with the mask.
		for _, v := range result {
			if math.Float64bits(v) == 1<<63 {
				return false
			}
		}
		return true
	}
}

// dsaRows provides contiguous rows in the precision used by the indexer.
// Contiguous F64 views already expose these values at their logical offset.
func dsaRows(t *tensor.Tensor) []float64 {
	if row := flatF64(t); row != nil {
		return row
	}
	return t.Cast(tensor.F64).Storage().F64()
}

// F32 also represents every F16 and BF16 key or value exactly.
func dsaF32Rows(t *tensor.Tensor) []float32 {
	if row := flatF32(t); row != nil {
		return row
	}
	return t.Cast(tensor.F32).Storage().F32()
}
