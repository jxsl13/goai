package nn

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func unscaleHalfNEON(out *float32, grad *uint16, count int, inv float32, bf16 bool) (ok bool)

// A finite half times an exactly representable FP32 reciprocal has at
// most 35 significant bits. The FP64 product is exact, so FP32 multiply
// rounds just once, like the original conversion at the store. Only a
// non-finite input can make the FP64 product non-finite. Replay those
// chunks to preserve the original NaN handling and overflow flag.
func unscaleHalfPrefix(out []float32, grad []uint16, dt tensor.Dtype, inv float64) int {
	n := len(grad) &^ 15
	if n < 64 || float64(float32(inv)) != inv || math.IsInf(inv, 0) {
		return 0
	}
	if !unscaleHalfNEON(&out[0], &grad[0], n, float32(inv), dt == tensor.BF16) {
		return 0
	}
	return n
}
