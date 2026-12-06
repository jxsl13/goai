//go:build amd64 && goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// QMatMulResidentGroup executes two or three packed BF16 decode projections.
func (*Backend) QMatMulResidentGroup(x *tensor.Tensor, weights []backend.ResidentWeight) ([3]*tensor.Tensor, bool, error) {
	const columns = checkpointBF16Columns
	var outs [3]*tensor.Tensor
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 || x.Dtype() != tensor.F32 ||
		!x.IsContiguous() || len(weights) < 2 || len(weights) > len(outs) {
		return outs, false, nil
	}
	k := x.Shape()[1]
	var group [3]*residentBF16Weight
	for i, handle := range weights {
		w, ok := handle.(*residentBF16Weight)
		if !ok || w == nil || w.k != k {
			return outs, false, nil
		}
		// Avoid taking the same read lock twice if a writer is pending.
		for _, prev := range group[:i] {
			if prev == w {
				return outs, false, nil
			}
		}
		group[i] = w
	}
	for _, w := range group[:len(weights)] {
		w.mu.RLock()
		defer w.mu.RUnlock()
		if w.packed == nil {
			return outs, false, nil
		}
	}

	var dst [3][]float32
	var ends [4]int
	for i, w := range group[:len(weights)] {
		outs[i] = tensor.New(tensor.F32, tensor.Shape{1, w.n})
		dst[i] = outs[i].Storage().F32()
		ends[i+1] = ends[i] + w.n/columns
	}
	input := x.Contiguous().Storage().F32()
	var scaled [3][]float32
	for i, w := range group[:len(weights)] {
		if w.half == nil {
			continue
		}
		scratch := getF32Raw(k)
		defer putF32(scratch)
		if checkpointHalfActivations(input[:k], *scratch, w.halfScale) {
			scaled[i] = *scratch
		}
	}
	parallelWork(ends[len(weights)], k*columns, func(lo, hi int) {
		for i, w := range group[:len(weights)] {
			from, end := max(lo, ends[i])-ends[i], min(hi, ends[i+1])-ends[i]
			if scaled[i] != nil {
				w.halfSingle(scaled[i], dst[i], from, end)
				continue
			}
			for tile := from; tile < end; tile++ {
				checkpointBF16Tile2x16(&input[0], &w.packed[tile*k*columns], &dst[i][tile*columns], k, k, w.n, 1)
			}
		}
	})
	return outs, true, nil
}
