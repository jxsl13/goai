package simd

import "math"

func allFiniteF32Scalar(input []float32) bool {
	for _, x := range input {
		if math.Float32bits(x)&0x7f800000 == 0x7f800000 {
			return false
		}
	}
	return true
}
