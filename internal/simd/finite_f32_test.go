package simd

import (
	"math"
	"testing"
)

func TestAllFiniteF32(t *testing.T) {
	finite := [...]uint32{0, 0x80000000, 1, 0x807fffff, 0x7f7fffff, 0xff7fffff}
	nonfinite := [...]uint32{0x7f800000, 0xff800000, 0x7f800001, 0xffc00001}
	for _, size := range []int{0, 1, 15, 16, 17, 31, 32, 33, 65} {
		storage := make([]float32, size+2)
		storage[0], storage[size+1] = float32(math.NaN()), float32(math.Inf(-1))
		input := storage[1 : size+1]
		for i := range input {
			input[i] = math.Float32frombits(finite[i%len(finite)])
		}
		if !AllFiniteF32(input) {
			t.Fatalf("length %d: rejected finite input", size)
		}
		for i, value := range input {
			for _, bits := range nonfinite {
				input[i] = math.Float32frombits(bits)
				if AllFiniteF32(input) {
					t.Fatalf("length %d, index %d: accepted non-finite value %#x", size, i, bits)
				}
			}
			input[i] = value
		}
	}
}
