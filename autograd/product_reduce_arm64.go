package autograd

import (
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func productRowsF32(dst, grad, x *float32, rows, cols, n int)

//go:noescape
func productRowsF64(dst, grad, x *float64, rows, cols, n int)

func supportsChannelProduct(dt tensor.Dtype, cols int) bool {
	return cols > 0 && cols%16 == 0 && (dt == tensor.F32 || dt == tensor.F64 || supportsHalfProduct(dt))
}

func productSum(dst, g, x *tensor.Tensor) bool {
	cols, n := dst.Numel(), g.Numel()
	var replay atomic.Bool
	run := func(start, end int) {
		i := start * 16
		width := (end - start) * 16
		rows := n / cols
		switch g.Dtype() {
		case tensor.F32:
			productRowsF32(&dst.Storage().F32()[i], &g.Storage().F32()[g.Offset()+i], &x.Storage().F32()[x.Offset()+i], rows, cols, width)
		case tensor.F64:
			productRowsF64(&dst.Storage().F64()[i], &g.Storage().F64()[g.Offset()+i], &x.Storage().F64()[x.Offset()+i], rows, cols, width)
		default:
			if !productRowsHalf(&dst.Storage().U16()[i], &g.Storage().U16()[g.Offset()+i], &x.Storage().U16()[x.Offset()+i], rows, cols, width, g.Dtype()) {
				replay.Store(true)
			}
		}
	}
	if cols >= 128 && n >= 1<<18 {
		parallel.Rows(cols/16, run)
	} else {
		run(0, cols/16)
	}
	return !replay.Load()
}
