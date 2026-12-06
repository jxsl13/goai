//go:build darwin && cgo

package metal

import (
	"math"
	"testing"
)

func TestCNNAbsBitsMatchesScalar(t *testing.T) {
	special := []uint32{0x80000000, 0x80000001, 0xff7fffff, 0x7f800000, 0xff800000, 0x7f800001, 0xffc00042}
	for _, size := range []int{0, 1, 63, 64, 4095, 4096, 4097, 8195} {
		storage := make([]float32, size+1)
		data := storage[1:]
		for i := range data {
			data[i] = float32((i*37)%120-60) / 17
		}
		if got, want := cnnAbsBits(data), cnnScalarAbsBits(data); got != want {
			t.Fatalf("length %d: vector %08x, scalar %08x", size, got, want)
		}
		if size == 0 {
			continue
		}
		for _, bits := range special {
			for _, i := range []int{0, size / 2, size - 1} {
				saved := data[i]
				data[i] = math.Float32frombits(bits)
				if got, want := cnnAbsBits(data), cnnScalarAbsBits(data); got != want {
					t.Fatalf("length %d, position %d: vector %08x, scalar %08x", size, i, got, want)
				}
				data[i] = saved
			}
		}
	}
}
