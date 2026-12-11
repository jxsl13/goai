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
	idxWidth := qIdx.Shape()[1]
	var packedKeys []float64
	if dsaRankTiles != nil && needsRanking && seq >= 256 && seq-topK >= 32 && idxDim >= 8 {
		packedKeys = dsaPackKeys(keyIndex, idxWidth)
	}
	parallelRows(seq, seq*dm, func(lo, hi int) {
		scores := make([]float64, seq)
		var rank []dsaRank
		var selectedAt, positions, indices []int
		var result []float64
		if needsRanking && hi > topK {
			rank = make([]dsaRank, hi)
			selectedAt = make([]int, hi)
			if topK > dsaSmallSelectLimit && hi >= 64 && topK <= hi/2 {
				indices = make([]int, hi-1)
			}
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
				if packedKeys != nil {
					dsaRankPacked(candidates, qrow, keyIndex, packedKeys, w, idxWidth, idxDim)
				} else {
					dsaRankScores(candidates, qrow, keyIndex, w, idxWidth, idxDim)
				}
				selectedAt[i] = i
				if !dsaSelectSmall(candidates, topK, selectedAt, i) &&
					!dsaSelectPartition(candidates, topK, selectedAt, indices, i) {
					sort.Slice(candidates, func(a, b int) bool { return candidates[a].s > candidates[b].s })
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

type dsaRank struct {
	j int
	s float64
}

const dsaPackedRows = 8

var dsaRankTiles func(candidates []dsaRank, query, packed, weights []float64, headWidth int)

// dsaPackKeys stores one feature across a block of keys in consecutive lanes.
func dsaPackKeys(keys []float64, width int) []float64 {
	stride := dsaPackedRows * width
	packed := make([]float64, len(keys)/stride*stride)
	for start := 0; start < len(packed); start += stride {
		tile := keys[start:][:stride]
		panel := packed[start:][:stride]
		for feature := range width {
			for lane := range dsaPackedRows {
				panel[feature*dsaPackedRows+lane] = tile[lane*width+feature]
			}
		}
	}
	return packed
}

func dsaRankPacked(candidates []dsaRank, query, keys, packed, weights []float64, width, headWidth int) {
	full := len(candidates) &^ (dsaPackedRows - 1)
	if full != 0 {
		dsaRankTiles(candidates[:full], query, packed, weights, headWidth)
	}
	if full < len(candidates) {
		tail := candidates[full:]
		dsaRankScores(tail, query, keys[full*width:], weights, width, headWidth)
		for i := range tail {
			tail[i].j += full
		}
	}
}

// dsaRankScores reuses each query feature across eight independent key dots.
// Every key keeps its ascending feature and head accumulation order.
func dsaRankScores(candidates []dsaRank, query, keys, weights []float64, width, headWidth int) {
	j := 0
	for ; j+8 <= len(candidates); j += 8 {
		var sums [8]float64
		for h, weight := range weights {
			base := h * headWidth
			off := j*width + base
			k0 := keys[off:][:headWidth]
			k1 := keys[off+width:][:headWidth]
			k2 := keys[off+2*width:][:headWidth]
			k3 := keys[off+3*width:][:headWidth]
			k4 := keys[off+4*width:][:headWidth]
			k5 := keys[off+5*width:][:headWidth]
			k6 := keys[off+6*width:][:headWidth]
			k7 := keys[off+7*width:][:headWidth]
			var s0, s1, s2, s3, s4, s5, s6, s7 float64
			for f, x := range query[base:][:headWidth] {
				s0 += x * k0[f]
				s1 += x * k1[f]
				s2 += x * k2[f]
				s3 += x * k3[f]
				s4 += x * k4[f]
				s5 += x * k5[f]
				s6 += x * k6[f]
				s7 += x * k7[f]
			}
			for lane, dot := range [8]float64{s0, s1, s2, s3, s4, s5, s6, s7} {
				if dot > 0 {
					sums[lane] += weight * dot
				}
			}
		}
		for lane, score := range sums {
			candidates[j+lane] = dsaRank{j + lane, score}
		}
	}
	for ; j < len(candidates); j++ {
		krow := keys[j*width:][:width]
		var score float64
		for h, weight := range weights {
			base := h * headWidth
			var dot float64
			for d := range headWidth {
				dot += query[base+d] * krow[base+d]
			}
			if dot > 0 {
				score += weight * dot
			}
		}
		candidates[j] = dsaRank{j, score}
	}
}

const dsaSmallSelectLimit = 16

// dsaSelectSmall marks the best topK-1 non-self positions when membership is
// unambiguous. Keep one extra score to detect a tied cutoff, and leave the
// input untouched so the ordinary sort can resolve ties or unordered scores.
func dsaSelectSmall(candidates []dsaRank, topK int, selectedAt []int, self int) bool {
	if topK > dsaSmallSelectLimit || topK > len(candidates)/4 {
		return false
	}
	var best [dsaSmallSelectLimit]dsaRank
	n := 0
	for _, c := range candidates {
		if math.IsNaN(c.s) {
			return false
		}
		if c.j == self || n == topK && c.s <= best[n-1].s {
			continue
		}
		if n < topK {
			n++
		}
		j := n - 1
		for j > 0 && c.s > best[j-1].s {
			best[j] = best[j-1]
			j--
		}
		best[j] = c
	}
	if best[topK-2].s == best[topK-1].s {
		return false
	}
	for _, c := range best[:topK-1] {
		selectedAt[c.j] = self
	}
	return true
}

// Partition indices instead of ranks so a tie at the cutoff can still use
// the original full sort. Keep one extra candidate to detect that tie.
func dsaSelectPartition(candidates []dsaRank, topK int, selectedAt, scratch []int, self int) bool {
	if scratch == nil || len(candidates) < 64 || topK > len(candidates)/2 {
		return false
	}
	indices := scratch[:0]
	minimum, maximum := math.Inf(1), math.Inf(-1)
	for i, candidate := range candidates {
		if math.IsNaN(candidate.s) {
			return false
		}
		if candidate.j != self {
			indices = append(indices, i)
			minimum = min(minimum, candidate.s)
			maximum = max(maximum, candidate.s)
		}
	}
	if minimum == maximum {
		return false
	}
	selectTopK(indices, topK, func(a, b int) bool {
		x, y := candidates[a].s, candidates[b].s
		if x != y {
			return x > y
		}
		return a < b
	})
	keep := indices[:topK]
	worst := 0
	for i := 1; i < len(keep); i++ {
		if candidates[keep[i]].s < candidates[keep[worst]].s {
			worst = i
		}
	}
	cutoff := candidates[keep[worst]].s
	for i, j := range keep {
		if i != worst && candidates[j].s == cutoff {
			return false
		}
	}
	for i, j := range keep {
		if i != worst {
			selectedAt[candidates[j].j] = self
		}
	}
	return true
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
		i := 0
		dim := len(query)
		for ; i+3 < len(positions); i += 4 {
			k0 := keys[positions[i]*width+off:][:dim]
			k1 := keys[positions[i+1]*width+off:][:dim]
			k2 := keys[positions[i+2]*width+off:][:dim]
			k3 := keys[positions[i+3]*width+off:][:dim]
			var s0, s1, s2, s3 float64
			for j, q := range query {
				s0 += q * float64(k0[j])
				s1 += q * float64(k1[j])
				s2 += q * float64(k2[j])
				s3 += q * float64(k3[j])
			}
			for j, dot := range [4]float64{s0, s1, s2, s3} {
				score := dot * scale
				scores[i+j] = score
				if score > maximum {
					maximum = score
				}
			}
		}
		for ; i < len(positions); i++ {
			key := keys[positions[i]*width+off:][:dim]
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
		i = 0
		for ; i+3 < len(positions); i += 4 {
			p0, p1 := scores[i]/sum, scores[i+1]/sum
			p2, p3 := scores[i+2]/sum, scores[i+3]/sum
			v0 := values[positions[i]*width+off:][:dim]
			v1 := values[positions[i+1]*width+off:][:dim]
			v2 := values[positions[i+2]*width+off:][:dim]
			v3 := values[positions[i+3]*width+off:][:dim]
			for j := range result {
				value := result[j]
				value += p0 * float64(v0[j])
				value += p1 * float64(v1[j])
				value += p2 * float64(v2[j])
				value += p3 * float64(v3[j])
				result[j] = value
			}
		}
		for ; i < len(positions); i++ {
			prob := scores[i] / sum
			row := values[positions[i]*width+off:][:dim]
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
