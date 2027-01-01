package half

import (
	"math"
	"testing"
)

// Place a single NaN in every position of the 32-word dispatch group.
// Neighboring groups must still widen signed zeros, infinities and
// subnormals correctly, and the final short tail must be untouched.
func TestHalfConversionGroups(t *testing.T) {
	const n = 3*32 + 7
	var src [n]uint16
	var dst [n]float32
	var back [n]uint16
	values := [...]uint16{0, 0x8000, 1, 0x8001, 0x3ff, 0x83ff, 0x400, 0x8400, 0x7bff, 0xfbff, 0x7c00, 0xfc00}
	for lane := range 32 {
		for i := range src {
			src[i] = values[(i+lane)%len(values)]
		}
		src[32+lane] = 0x7c01 | uint16(lane<<3) | uint16(lane%2)<<15
		WidenF16Words(dst[:], src[:])
		NarrowF16Words(back[:], dst[:])
		for i, word := range src {
			want := WidenF16(word)
			if math.Float32bits(dst[i]) != math.Float32bits(want) || back[i] != NarrowF16(want) {
				t.Fatalf("lane %d index %d word %04x got %08x/%04x want %08x/%04x", lane, i, word, math.Float32bits(dst[i]), back[i], math.Float32bits(want), NarrowF16(want))
			}
		}
	}
}

// NaNs with only low mantissa bits set must not round to infinity.
// The output keeps the sign and discards all payload bits.
func TestNarrowF16NaNPayloads(t *testing.T) {
	var in [64]float32
	var out [64]uint16
	for i := range in {
		payload := uint32(1) << uint(i%23)
		if i >= 46 {
			payload |= 0x400000
		}
		in[i] = math.Float32frombits(uint32(i%2)<<31 | 0x7f800000 | payload)
	}
	NarrowF16Words(out[:], in[:])
	for i, w := range out {
		if want := 0x7e00 | uint16(i%2)<<15; w != want {
			t.Fatalf("bits %08x got %04x want %04x", math.Float32bits(in[i]), w, want)
		}
	}
}
