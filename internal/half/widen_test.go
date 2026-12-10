package half

import (
	"math"
	"testing"
)

func TestWidenMatrixBitPatterns(t *testing.T) {
	const rows, cols, pad = 256, 256, 3
	for _, bf := range []bool{false, true} {
		for _, strides := range [][2]int{{cols, 1}, {cols + 1, 1}, {1, rows}} {
			s0, s1 := strides[0], strides[1]
			src := make([]uint16, 1+(rows-1)*s0+(cols-1)*s1+1)
			dst := make([]float32, rows*(cols+pad))
			for i := range rows {
				for j := range cols {
					src[1+i*s0+j*s1] = uint16(i*cols + j)
				}
			}
			for i := range dst {
				dst[i] = -17
			}
			WidenMatrix(dst, src, rows, cols, cols+pad, s0, s1, 1, bf)
			for i := range rows {
				for j := range cols {
					bits := uint16(i*cols + j)
					var want float32
					if bf {
						want = math.Float32frombits(uint32(bits) << 16)
					} else {
						want = f16ToF32Bits(bits)
					}
					if s0 != cols || s1 != 1 {
						want = float32(float64(want))
					}
					if got := math.Float32bits(dst[i*(cols+pad)+j]); got != math.Float32bits(want) {
						t.Fatalf("bf16=%t strides=%v input=%04x got=%08x want=%08x", bf, strides, bits, got, math.Float32bits(want))
					}
				}
				for j := range pad {
					if dst[i*(cols+pad)+cols+j] != -17 {
						t.Fatal("overwrote destination padding")
					}
				}
			}
		}
	}
}

func TestWidenF16WordsTail(t *testing.T) {
	const guard = -12345
	for n := 0; n <= 97; n++ {
		src := make([]uint16, n+3)
		dst := make([]float32, n+2)
		dst[0], dst[n+1] = guard, guard
		for i := range n {
			src[i+3] = uint16(i*4433 + 29)
		}
		WidenF16Words(dst[1:n+1], src[3:])
		for i, h := range src[3:] {
			if math.Float32bits(dst[1+i]) != math.Float32bits(f16ToF32Bits(h)) {
				t.Fatalf("length %d: different value at %d", n, i)
			}
		}
		if dst[0] != guard || dst[n+1] != guard {
			t.Fatalf("length %d: overwrote guard", n)
		}
	}
}
