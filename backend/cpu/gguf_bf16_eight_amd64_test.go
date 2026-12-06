//go:build goexperiment.simd

package cpu

import (
	"math"
	"testing"
)

func TestCheckpointBF16EightRows(t *testing.T) {
	if !gemmHasAVX512 {
		t.Skip("AVX-512 unavailable")
	}
	const k, lda, ldc = 133, 139, 23
	input, weights := make([]float32, 8*lda), make([]uint16, k*16)
	for i := range input {
		input[i] = float32((i*37)%77-38) / 19
	}
	for i := range weights {
		weights[i] = uint16(math.Float32bits(float32((i*31)%89-44)/17) >> 16)
	}
	for i, bits := range []uint16{0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc4} {
		weights[i] = bits
	}
	want, got := make([]float32, 8*ldc), make([]float32, 8*ldc)
	checkpointBF16Tile4x16AVX512(&input[0], &weights[0], &want[0], k, lda, ldc)
	checkpointBF16Tile4x16AVX512(&input[4*lda], &weights[0], &want[4*ldc], k, lda, ldc)
	checkpointBF16Tile8x16AVX512(&input[0], &weights[0], &got[0], k, lda, ldc)
	for i, value := range want {
		if math.Float32bits(got[i]) != math.Float32bits(value) {
			t.Fatalf("output %d: got bits %08x, want %08x", i, math.Float32bits(got[i]), math.Float32bits(value))
		}
	}
}
