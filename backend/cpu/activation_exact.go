package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/simd"
)

// Use the ordered FP64 exponential and stable sigmoid kernels in the
// default ARM64 build. The native FP32 experiment has separate kernels.
const wideActivation = runtime.GOARCH == "arm64" && !vexpF32Fast

// Keep the exponential tile on the stack. The stable log1p branch
// uses the original input and rounds only at the destination.
func softplusExactF32(dst, src []float32) {
	var exps [128]float64
	for start := 0; start < len(dst); start += len(exps) {
		n := min(len(exps), len(dst)-start)
		x := src[start:][:n]
		for j, v := range x {
			z := float64(v)
			if z > 0 {
				z = -z
			}
			exps[j] = z
		}
		simd.ExpScaledF64(exps[:n], exps[:n], 1)
		for j, v := range x {
			z := math.Log1p(exps[j])
			if v > 0 {
				z += float64(v)
			}
			dst[start+j] = float32(z)
		}
	}
}
