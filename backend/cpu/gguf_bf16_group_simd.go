//go:build amd64 && goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// SupportsResidentBF16GroupRows reports the available grouped prompt shapes.
func (*Backend) SupportsResidentBF16GroupRows(rows int) bool {
	return rows == 1 || gemmHasAVX512 && (rows == 16 || rows == 24 || rows == 32)
}

// QMatMulResidentGroup executes two or three packed BF16 decode projections.
func (b *Backend) QMatMulResidentGroup(x *tensor.Tensor, weights []backend.ResidentWeight) ([3]*tensor.Tensor, bool, error) {
	const columns = checkpointBF16Columns
	var outs [3]*tensor.Tensor
	if x == nil || x.Ndim() != 2 || !b.SupportsResidentBF16GroupRows(x.Shape()[0]) || x.Dtype() != tensor.F32 ||
		!x.IsContiguous() || len(weights) < 2 || len(weights) > len(outs) {
		return outs, false, nil
	}
	rows, k := x.Shape()[0], x.Shape()[1]
	input := x.Contiguous().Storage().F32()[:rows*k]
	project := func(packed *uint16, dst []float32, n int) {
		checkpointBF16Tile2x16(&input[0], packed, &dst[0], k, k, n, 1)
	}
	if rows != 1 {
		tileRows := rows
		if rows == 32 {
			tileRows = 16
		}
		kernel := checkpointBF16WideRowKernel(tileRows, input)
		if kernel == nil {
			return outs, false, nil
		}
		project = func(packed *uint16, dst []float32, n int) {
			for r := 0; r < rows; r += tileRows {
				kernel(&input[r*k], packed, &dst[r*n], k, k, n)
			}
		}
	}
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
		outs[i] = tensor.New(tensor.F32, tensor.Shape{rows, w.n})
		dst[i] = outs[i].Storage().F32()
		ends[i+1] = ends[i] + w.n/columns
	}
	parallelBF16PromptWork(ends[len(weights)], rows*k*columns, rows, func(lo, hi int) {
		for i, w := range group[:len(weights)] {
			from, end := max(lo, ends[i])-ends[i], min(hi, ends[i+1])-ends[i]
			for tile := from; tile < end; tile++ {
				project(&w.packed[tile*k*columns], dst[i][tile*columns:], w.n)
			}
		}
	})
	return outs, true, nil
}
