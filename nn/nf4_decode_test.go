package nn

import (
	"math"
	"testing"
)

func TestNF4DecodeF32Bits(t *testing.T) {
	// Cover every nibble pair and offset the source and destination so
	// vector loads and stores cannot assume alignment. Include blocks that
	// require multiplying in FP64 before narrowing to FP32.
	special := []float64{0, math.Copysign(0, -1), math.SmallestNonzeroFloat32, math.MaxFloat32,
		math.SmallestNonzeroFloat64, math.MaxFloat64, math.Inf(1), math.Float64frombits(0x7ff8abcde0000000)}
	for _, n := range []int{16383, 16384, 16385, 16448, 65536} {
		packed := make([]byte, 1+(n+1)/2)[1:]
		for i := range packed {
			packed[i] = byte(i * 37)
		}
		scales := make([]float64, 1+(n-1)/64)
		for i := range scales {
			scales[i] = math.Sqrt(float64(i+1)) / 11
		}
		copy(scales, special)
		buf := make([]float32, n+2)
		buf[0], buf[n+1] = 17, 42
		decodeNF4(buf[1:n+1], packed, scales, 64)
		if buf[0] != 17 || buf[n+1] != 42 {
			t.Fatalf("n=%d wrote past destination", n)
		}
		for i, v := range buf[1 : n+1] {
			code := (packed[i/2] >> (4 * (i % 2))) & 15
			want := float32(scales[i/64] * nf4Codes[code])
			if math.Float32bits(v) != math.Float32bits(want) {
				t.Fatalf("n=%d element %d got %08x want %08x", n, i, math.Float32bits(v), math.Float32bits(want))
			}
		}
	}
}
