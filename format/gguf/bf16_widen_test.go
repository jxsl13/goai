package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestDequantBF16BitPatterns(t *testing.T) {
	// Offset by a byte to exercise unaligned loads, and cover the scalar tail.
	raw := make([]byte, 1+2*(1<<16+15))[1:]
	for i := range len(raw) / 2 {
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(i))
	}
	for _, n := range []int{0, 1, 15, 16, 17, len(raw) / 2} {
		dst := make([]float32, n+1)
		dst[n] = 1
		dequantBF16Into(dst[:n], raw[:2*n])
		for i, v := range dst[:n] {
			if got, want := math.Float32bits(v), uint32(uint16(i))<<16; got != want {
				t.Fatalf("n=%d word %04x: got %08x, want %08x", n, i, got, want)
			}
		}
		if dst[n] != 1 {
			t.Fatalf("wrote past %d values", n)
		}
	}
}

func BenchmarkDequantBF16Row(b *testing.B) {
	const width = 2048
	raw := make([]byte, 2*width)
	dst := make([]float32, width)
	for i := range width {
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(i))
	}
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	for b.Loop() {
		dequantBF16Into(dst, raw)
	}
}
