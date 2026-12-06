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
	// Force one raw block between two compressed blocks in each output tile.
	w[16*16] = 0xb080
	w[k*16+16*16] = 0x4200
	stream, offsets := encodeCheckpointBF16Pack12(w, k, n)
	if len(offsets) != 2 || len(stream) != 2*(2*(4+16*24)+4+16*32) {
		t.Fatalf("unexpected block layout: %v, %d bytes", offsets, len(stream))
	}
	x := make([]float32, k)
	for i := range x {
		x[i] = float32((i*17)%21-10) / 7
	}
	var want, got [n]float32
	for t := range offsets {
		checkpointBF16Tile1x16AVX512(&x[0], &w[t*k*16], &want[t*16], k, k, n)
		checkpointBF16Pack12Tile(&x[0], &stream[offsets[t]], &got[t*16], k/16)
	}
	for i := range want {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			t.Fatalf("column %d: got bits %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(want[i]))
		}
	}
}
