package strided

import (
	"math"
	"testing"
)

func TestTransposeF32Bands(t *testing.T) {
	for _, dims := range [][2]int{{32, 32}, {65, 97}, {128, 256}, {513, 33}, {17, 11}} {
		rows, cols := dims[0], dims[1]
		src, dst := make([]float32, rows*cols), make([]float32, rows*cols)
		for i := range src {
			src[i] = math.Float32frombits(uint32(i) * 2654435761)
		}
		src[0] = math.Float32frombits(0x80000000)
		src[1] = math.Float32frombits(0x7f812345)
		for lo := 0; lo < cols; lo += 37 {
			TransposeF32(dst, src, rows, cols, lo, min(lo+37, cols))
		}
		for i, v := range src {
			if math.Float32bits(dst[(i%cols)*rows+i/cols]) != math.Float32bits(v) {
				t.Fatalf("%v changed bits at %d", dims, i)
			}
		}
	}
}
