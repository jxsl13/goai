package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func mulRowsF32(dst, x, scale *float32, rows, cols int)

//go:noescape
func mulRowsF64(dst, x, scale *float64, rows, cols int)

func mulF32(dst, a, b []float32) {
	n := len(dst) &^ 15
	if n > 0 {
		_ = a[n-1]
		_ = b[n-1]
		mulRowsF32(&dst[0], &a[0], &b[0], 1, n)
	}
	simd.MulF32(dst[n:], a[n:], b[n:])
}

func mulF64(dst, a, b []float64) {
	n := len(dst) &^ 7
	if n > 0 {
		_ = a[n-1]
		_ = b[n-1]
		mulRowsF64(&dst[0], &a[0], &b[0], 1, n)
	}
	simd.MulF64(dst[n:], a[n:], b[n:])
}

// Rewind the channel vector at each row instead of duplicating it
// into a broadcast tile. Preserve operand order for NaN propagation.
func channelRows(op backend.Op, out, full, small *tensor.Tensor, cols int) bool {
	if (op != backend.OpMul && op != backend.OpAdd) || cols <= 0 || out.Numel() == 0 {
		return false
	}
	rows := out.Numel() / cols
	switch out.Dtype() {
	case tensor.F32:
		if cols%16 != 0 {
			return false
		}
		dst, x, s := out.Storage().F32(), binaryF32(full), binaryF32(small)
		parallelWork(rows, cols, func(lo, hi int) {
			if op == backend.OpMul {
				mulRowsF32(&dst[lo*cols], &x[lo*cols], &s[0], hi-lo, cols)
			} else {
				addBiasRowsF32NEON(&dst[lo*cols], &x[lo*cols], &s[0], hi-lo, cols)
			}
		})
	case tensor.F64:
		if cols%8 != 0 {
			return false
		}
		dst, x, s := out.Storage().F64(), binaryF64(full), binaryF64(small)
		parallelWork(rows, cols, func(lo, hi int) {
			if op == backend.OpMul {
				mulRowsF64(&dst[lo*cols], &x[lo*cols], &s[0], hi-lo, cols)
			} else {
				addBiasRowsF64NEON(&dst[lo*cols], &x[lo*cols], &s[0], hi-lo, cols)
			}
		})
	default:
		return false
	}
	return true
}
