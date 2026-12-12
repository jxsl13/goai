//go:build !arm64

package simd

// AllFiniteF32 reports whether every value in input is finite.
func AllFiniteF32(input []float32) bool {
	return allFiniteF32Scalar(input)
}
