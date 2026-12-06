//go:build amd64 && (goexperiment.simd || bf16resident)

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
	input := x.Contiguous().Storage().F32()[:k]
	project, widened := checkpointBF16GroupProjection(input)
	if widened != nil {
		defer putF64(widened)
	}
	parallelBF16DecodeWork(ends[len(weights)], k*columns, func(lo, hi int) {
		for i, w := range group[:len(weights)] {
			from, end := max(lo, ends[i])-ends[i], min(hi, ends[i+1])-ends[i]
			for tile := from; tile < end; tile++ {
				project(&w.packed[tile*k*columns], &dst[i][tile*columns], k, w.n)
			}
		}
	})
	if widened != nil {
		for _, output := range dst[:len(weights)] {
			for _, value := range output {
				if value != value {
					return [3]*tensor.Tensor{}, false, nil
				}
			}
		}
	}
	return outs, true, nil
}
