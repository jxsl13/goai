package bf16amx

import (
	"math"
	"testing"
)

func TestGram16AndStridedTile(t *testing.T) {
	if !Available() {
		t.Skip("requires AMX")
	}
	const stride = 96
	for _, k := range []int{1, 16, 513, 4096} {
		a := alignBF16AMXF64(make([]float64, k*16+16), 128)[:k*16]
		b := alignBF16AMXF64(make([]float64, k*stride+32), 256)[:k*stride]
		for i := range a {
			a[i] = math.Sin(float64(i) * .314)
		}
		for i := range b {
			b[i] = math.Cos(float64(i) * .15)
		}
		var gram [256]float64
		Gram16F64(&a[0], &gram[0], k)
		out := make([]float64, 16*stride)
		TileF64Strided(&a[0], &b[32], &out[32], k, stride)
		for i := range 16 {
			for j := range stride {
				var x, y float64
				for h := range k {
					if j < 16 {
						x = math.FMA(a[h*16+i], a[h*16+j], x)
					}
					if j >= 32 && j < 64 {
						y = math.FMA(a[h*16+i], b[h*stride+j], y)
					}
				}
				if j < 16 && gram[i*16+j] != x {
					t.Fatalf("gram k=%d [%d,%d] got %g want %g", k, i, j, gram[i*16+j], x)
				}
				if out[i*stride+j] != y {
					t.Fatalf("tile k=%d [%d,%d] got %g want %g", k, i, j, out[i*stride+j], y)
				}
			}
		}
	}
}

func TestTransposeBlockF64(t *testing.T) {
	const rows, cols, srcStride, dstStride = 12, 20, 23, 17
	src := make([]float64, rows*srcStride)
	dst := make([]float64, cols*dstStride)
	for i := range src {
		src[i] = float64(i + 1)
	}
	TransposeBlockF64(&dst[2], &src[1], rows, cols, srcStride, dstStride)
	for i, v := range dst {
		col, row := i/dstStride, i%dstStride-2
		var want float64
		if row >= 0 && row < rows {
			want = src[row*srcStride+1+col]
		}
		if v != want {
			t.Fatalf("destination %d got %g want %g", i, v, want)
		}
	}
}
