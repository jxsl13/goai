package cpu

import (
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func halfF16NEON(dst, a, b *uint16, n int, mul bool) (ok bool)

//go:noescape
func halfBF16NEON(dst, a, b *uint16, n int, mul bool) (ok bool)

func (op halfBinary) vector(dst, a, b []uint16) int {
	n := len(dst) &^ 15
	if n == 0 {
		return 0
	}
	_ = a[n-1]
	_ = b[n-1]
	var ok bool
	if op.dtype == tensor.F16 {
		ok = halfF16NEON(&dst[0], &a[0], &b[0], n, op.mul)
	} else if half.NativeBF16() {
		ok = halfBF16NEON(&dst[0], &a[0], &b[0], n, op.mul)
	}
	// Replay from the independent input slices for NaN payload handling
	// or non-default floating-point control settings.
	if !ok {
		return 0
	}
	return n
}
