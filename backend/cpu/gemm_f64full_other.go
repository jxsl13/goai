//go:build !(arm64 && goexperiment.simd)

package cpu

func gemmF64Full(_, _, _ []float64, _, _, _ int) bool { return false }

// The final partial panel uses the same vector boundary and scalar tail
// as the corresponding columns in an ordinary matrix multiplication.
func gemmF64TransposedPanel(a, b, c []float64, m, k, n int) {
	gemmF64Band(a, b, c, 0, m, k, n)
}
