//go:build goexperiment.simd && bf16dot4

package cpu

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestCheckpointBF16Dot4MatchesAVX512(t *testing.T) {
	if !gemmHasAVX512 {
		t.Skip("AVX-512 unavailable")
	}
	rng := rand.New(rand.NewPCG(123, 456))
	for _, k := range []int{124, 128, 576, 1536, 2048} {
		x, w := make([]float32, k), make([]uint16, k*16)
		for i := range x {
			x[i] = float32(rng.NormFloat64()) / 8
		}
		for i := range w {
			w[i] = uint16(math.Float32bits(float32(rng.NormFloat64())/32) >> 16)
		}
		var want, got [16]float32
		checkpointBF16Tile1x16AVX512(&x[0], &w[0], &want[0], k, k, 16)
		checkpointBF16AVX512Single(&x[0], &w[0], &got[0], k, k, 16)
		for i := range got {
			difference := math.Abs(float64(got[i]) - float64(want[i]))
			if difference > 1e-6 || math.IsNaN(difference) {
				t.Fatalf("width %d, column %d: got %.9f, want %.9f", k, i, got[i], want[i])
			}
		}
	}
}
