package half

import (
	"math"
	"testing"
)

func TestNarrowWords(t *testing.T) {
	// Cover every upper half-word with low bits on both sides of ties,
	// including signed zero, subnormals, infinities and signaling NaNs.
	var src []float32
	for hi := range uint32(65536) {
		for _, lo := range []uint32{0, 1, 0xfff, 0x1000, 0x1001, 0x7fff, 0x8000, 0x8001, 0xffff} {
			src = append(src, math.Float32frombits(hi<<16|lo))
		}
	}
	// The halfway points in the binary16 subnormal range have wider spacing.
	for j := range 1024 {
		mid := float32(2*j+1) * 0x1p-25
		for _, x := range []float32{math.Nextafter32(mid, 0), mid, math.Nextafter32(mid, 1)} {
			src = append(src, x, -x)
		}
	}
	for _, tc := range []struct {
		name   string
		bulk   func([]uint16, []float32)
		scalar func(float32) uint16
	}{{"F16", NarrowF16Words, NarrowF16}, {"BF16", NarrowBF16Words, NarrowBF16}} {
		t.Run(tc.name, func(t *testing.T) {
			check := func(s []float32) {
				got := make([]uint16, len(s)+2)
				got[0], got[len(got)-1] = 17, 23
				tc.bulk(got[1:len(got)-1], s)
				if got[0] != 17 || got[len(got)-1] != 23 {
					t.Fatal("overwrote guard")
				}
				for i, x := range s {
					if want := tc.scalar(x); got[i+1] != want {
						t.Fatalf("index %d bits %08x: got %04x want %04x", i, math.Float32bits(x), got[i+1], want)
					}
				}
			}
			check(src)
			for n := range 49 {
				check(src[1 : 1+n])
			}
		})
	}
}
