package autograd

import (
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func sumRowsF32(dst, src *float32, rows, cols, n int)

//go:noescape
func sumRowsF64(dst, src *float64, rows, cols, n int)

// Use whole cache lines of independent columns. No widening or
// reassociation is allowed for broadcast gradient accumulation.
func nativeBroadcastSum(dst, src *tensor.Tensor) bool {
	cols := dst.Numel()
	if cols == 0 || cols%16 != 0 || src.Numel() < cols || (src.Dtype() != tensor.F32 && src.Dtype() != tensor.F64) {
		return false
	}
	rows := src.Numel() / cols
	run := func(lo, hi int) {
		i := lo * 16
		n := (hi - lo) * 16
		if src.Dtype() == tensor.F32 {
			sumRowsF32(&dst.Storage().F32()[i], &src.Storage().F32()[src.Offset()+i], rows, cols, n)
		} else {
			sumRowsF64(&dst.Storage().F64()[i], &src.Storage().F64()[src.Offset()+i], rows, cols, n)
		}
	}
	if cols >= 128 && src.Numel() >= 1<<18 {
		parallel.Rows(cols/16, run)
	} else {
		run(0, cols/16)
	}
	return true
}
