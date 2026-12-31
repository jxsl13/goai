package bf16amx

import (
	"math"
	"testing"
	"unsafe"
)

func TestTileF64Add(t *testing.T) {
	if !Available() {
		t.Skip("physical M2 AMX unavailable")
	}
	const k = 535
	aligned := func(n int) []float64 {
		data := make([]float64, n+32)
		offset := int((-uintptr(unsafe.Pointer(&data[0])) & 255) / 8)
		return data[offset:][:n]
	}
	a, b := aligned(k*16), aligned(k*32)
	for i := range a {
		a[i] = math.Sin(float64(i) * 0.71)
	}
	for i := range b {
		b[i] = math.Cos(float64(i) * 0.37)
	}
	for _, stride := range []int{32, 48} {
		got, want := aligned(stride*16), aligned(stride*16)
		for i := range got {
			got[i] = 123
			want[i] = 123
		}
		TileF64(&a[0], &b[0], &want[0], k, stride)
		TileF64(&a[0], &b[0], &got[0], 256, stride)
		TileF64Add(&a[256*16], &b[256*32], &got[0], 256, stride)
		TileF64Add(&a[512*16], &b[512*32], &got[0], k-512, stride)
		for i, v := range got {
			if math.Float64bits(v) != math.Float64bits(want[i]) {
				t.Fatalf("stride %d at %d got %x want %x", stride, i, v, want[i])
			}
		}
	}
}
