//go:build goexperiment.simd && bf16pack12

package cpu

import (
	"math"
	"testing"
)

func TestCheckpointBF16Pack12MatchesAVX512(t *testing.T) {
	if !gemmHasAVX512 {
		t.Skip("AVX-512 unavailable")
	}
	const k, n = 48, 32
	w := make([]uint16, k*n)
	for i := range w {
		w[i] = 0x3800 | uint16((i*37+7)&0x7ff)
		if i%3 == 0 {
			w[i] |= 0x8000
		}
	}
	stream, offsets := encodeCheckpointBF16Pack12(w, k, n)
	if len(offsets) != 1 || len(stream) != len(w)*2 {
		t.Fatalf("unexpected panel layout: %v, %d bytes", offsets, len(stream))
	}
	x := make([]float32, k)
	for i := range x {
		x[i] = float32((i*17)%21-10) / 7
	}
	var want, got [n]float32
	for tile := range n / 16 {
		checkpointBF16Tile1x16AVX512(&x[0], &w[tile*k*16], &want[tile*16], k, k, n)
	}
	checkpointBF16Unpack32(&x[0], &stream[0], &got[0], k)
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("column %d: got bits %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
}
