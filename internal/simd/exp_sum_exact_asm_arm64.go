package simd

// The exact assembly helpers share one constant table. Both ARM64
// builds use the widened FP32 sum, while the other callers choose
// their implementations at build time.
//
//go:noescape
func expSumF32ExactNEON(dst *float64, src *float32, length int, bias float64) (sum float64, done int)

//go:noescape
func expSumF64ExactNEON(dst, src *float64, length int, bias float64) (sum float64, done int)

//go:noescape
func expScaledF64ExactNEON(dst, src *float64, length int, scale float64) (done int)

//go:noescape
func sigmoidF64ExactNEON(dst, src *float64, length int) (done int)

//go:noescape
func expSumF32ScaledExactNEON(src *float32, length int, scale, bias float64) (sum float64, done int)

//go:noescape
func expSumRoundedF32NEON(dst, src *float32, length int, bias float32) (sum float64, done int)

//go:noescape
func expSumSoftmaxF32NEON(dst, src *float32, length int, bias float64) (sum float64, done int)

//go:noescape
func activationPairNEON(dst, src, grad *float32, length int, silu bool) (done int)

// ActivationPrefix evaluates SiLU or sigmoid on an even prefix. A
// gradient requests SiLU backward or the softplus derivative instead.
func ActivationPrefix(dst, src, grad []float32, silu bool) int {
	n := len(src) &^ 1
	if n == 0 {
		return 0
	}
	var g *float32
	if grad != nil {
		g = &grad[:n][0]
	}
	return activationPairNEON(&dst[:n][0], &src[0], g, n, silu)
}
