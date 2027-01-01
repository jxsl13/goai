package half

import (
	"math"
	"testing"
)

// Always check the integer fallback, including on CPUs where the
// runtime dispatch normally uses a native BF16 instruction.
func TestNarrowBF16Integer(t *testing.T) {
	const n = 1 << 16
	src := make([]float32, n+1)
	dst := make([]uint16, n+2)
	dst[0], dst[n+1] = 17, 23
	for _, low := range []uint32{0, 1, 0x7fff, 0x8000, 0x8001, 0xffff} {
		for i := range n {
			src[i+1] = math.Float32frombits(uint32(i)<<16 | low)
		}
		narrowBF16Blocks(&dst[1], &src[1], n)
		for i, x := range src[1:] {
			if got, want := dst[i+1], NarrowBF16(x); got != want {
				t.Fatalf("bits %08x got %04x want %04x", math.Float32bits(x), got, want)
			}
		}
		if dst[0] != 17 || dst[n+1] != 23 {
			t.Fatal("overwrote output guard")
		}
	}
}
