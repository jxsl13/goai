//go:build goexperiment.simd && bf16half

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestCheckpointHalfMatchesBF16AVX512(t *testing.T) {
	if !gemmHasAVX512 {
		t.Skip("AVX-512 unavailable")
	}
	rng := rand.New(rand.NewPCG(123, 456))
	for _, k := range []int{32, 576, 1536} {
		x, scaled, w := make([]float32, k), make([]float32, k), make([]uint16, k*16)
		for i := range x {
			x[i] = float32(rng.NormFloat64()) / 8
		}
		for i := range w {
			w[i] = uint16(math.Float32bits(float32(rng.NormFloat64())/32) >> 16)
		}
		// Exercise the exact half-subnormal representation and signed zero.
		w[0] = 0x3080
		w[1] = 0x8000
		w[2] = 0x3700
		w[3] = 0x3f80
		half, scale := prepareCheckpointHalf(w)
		if half == nil || !checkpointHalfActivations(x, scaled, scale) {
			t.Fatal("expected lossless conversion")
		}
		var want, got [16]float32
		checkpointBF16Tile1x16AVX512(&x[0], &w[0], &want[0], k, k, 16)
		checkpointHalfTile(&scaled[0], &half[0], &got[0], k)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("width %d, column %d: got %.9f, want %.9f", k, i, got[i], want[i])
			}
		}
	}
}
