package half

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestWidenF16LEBitPatterns(t *testing.T) {
	// Odd starting address and length exercise unaligned loads and the tail.
	const n = 1<<16 + 3
	raw := make([]byte, 1+2*n)
	for i := range n {
		binary.LittleEndian.PutUint16(raw[1+2*i:], uint16(i*13))
	}
	out := make([]float32, n+2)
	out[0], out[n+1] = -17, -17
	WidenF16LE(out[1:n+1], raw[1:])
	for i, v := range out[1 : n+1] {
		h := uint16(i * 13)
		exp, frac := int(h>>10&31), int(h&1023)
		var want uint32
		switch exp {
		case 0:
			want = math.Float32bits(float32(math.Ldexp(float64(frac), -24)))
		case 31:
			want = 0x7f800000 | uint32(frac)<<13
		default:
			want = math.Float32bits(float32(math.Ldexp(float64(1024+frac), exp-25)))
		}
		want |= uint32(h&0x8000) << 16
		if got := math.Float32bits(v); got != want || math.Float32bits(WidenF16(h)) != want {
			t.Fatalf("input %04x: got %08x, want %08x", h, got, want)
		}
	}
	if out[0] != -17 || out[n+1] != -17 {
		t.Fatal("overwrote output guard")
	}
}
