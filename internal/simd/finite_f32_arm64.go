package simd

//go:noescape
func finiteF32Blocks(input *float32, count int) bool

// AllFiniteF32 reports whether every value in input is finite.
func AllFiniteF32(input []float32) bool {
	if count := len(input) &^ 15; count > 0 {
		if !finiteF32Blocks(&input[0], count) {
			return false
		}
		input = input[count:]
	}
	return allFiniteF32Scalar(input)
}
