package cpu

import (
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func halfF16NEON(dst, a, b *uint16, n, rows int, mul bool) (ok bool)

//go:noescape
func halfBF16NEON(dst, a, b *uint16, n, rows int, mul bool) (ok bool)

func (op halfBinary) vector(dst, a, b []uint16) int {
	n := len(dst) &^ 15
	if n == 0 {
		return 0
	}
	_ = a[n-1]
	_ = b[n-1]
	var ok bool
	if op.dtype == tensor.F16 {
		ok = halfF16NEON(&dst[0], &a[0], &b[0], n, 1, op.mul)
	} else if half.NativeBF16() {
		ok = halfBF16NEON(&dst[0], &a[0], &b[0], n, 1, op.mul)
	}
	// Replay from the independent input slices for NaN payload handling
	// or non-default floating-point control settings.
	if !ok {
		return 0
	}
	return n
}

// Reuse the channel vector directly for every full row. The original
// operands remain available for replay if any row produces a NaN.
func (op halfBinary) channelRows(dst, x, s []uint16, cols int) bool {
	if cols <= 0 || cols%16 != 0 || len(dst) == 0 || len(dst)%cols != 0 || len(x) < len(dst) || len(s) < cols {
		return false
	}
	if op.dtype == tensor.BF16 && !half.NativeBF16() {
		return false
	}
	parallelWork(len(dst)/cols, cols, func(lo, hi int) {
		i := lo * cols
		var ok bool
		if op.dtype == tensor.F16 {
			ok = halfF16NEON(&dst[i], &x[i], &s[0], cols, hi-lo, op.mul)
		} else {
			ok = halfBF16NEON(&dst[i], &x[i], &s[0], cols, hi-lo, op.mul)
		}
		if !ok {
			for j := i; j < hi*cols; j += cols {
				op.tiles(dst[j:j+cols], x[j:j+cols], s[:cols])
			}
		}
	})
	return true
}
