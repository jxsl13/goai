package autograd

import (
	"sync/atomic"

	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func sumRowsF16(dst, src *uint16, rows, cols, n int) (ok bool)

//go:noescape
func sumRowsBF16(dst, src *uint16, rows, cols, n int) (ok bool)

func halfSumPrefix(dst, src []uint16, dt tensor.Dtype) int {
	n := len(dst) &^ 15
	if n == 0 || len(src) < len(dst) {
		return 0
	}
	rows := len(src) / len(dst)
	if dt == tensor.BF16 && !half.NativeBF16() {
		return 0
	}
	var replay atomic.Bool
	run := func(lo, hi int) {
		i := lo * 16
		count := (hi - lo) * 16
		var ok bool
		if dt == tensor.F16 {
			ok = sumRowsF16(&dst[i], &src[i], rows, len(dst), count)
		} else {
			ok = sumRowsBF16(&dst[i], &src[i], rows, len(dst), count)
		}
		if !ok {
			replay.Store(true)
		}
	}
	if n >= 128 && len(src) >= 1<<18 {
		parallel.Rows(n/16, run)
	} else {
		run(0, n/16)
	}
	if replay.Load() {
		// Replay from positive zero for nondefault FPCR or a NaN result.
		clear(dst[:n])
		return 0
	}
	return n
}

func supportsHalfProduct(dt tensor.Dtype) bool {
	return dt == tensor.F16 || dt == tensor.BF16 && half.NativeBF16()
}

//go:noescape
func productRowsF16(dst, grad, x *uint16, rows, cols, n int) (ok bool)

//go:noescape
func productRowsBF16(dst, grad, x *uint16, rows, cols, n int) (ok bool)

func productRowsHalf(dst, grad, x *uint16, rows, cols, n int, dt tensor.Dtype) bool {
	if dt == tensor.F16 {
		return productRowsF16(dst, grad, x, rows, cols, n)
	}
	return productRowsBF16(dst, grad, x, rows, cols, n)
}
