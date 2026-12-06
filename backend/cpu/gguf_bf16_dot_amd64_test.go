//go:build goexperiment.simd && bf16dot

package cpu

import (
	"slices"
	"testing"
)

func TestResidentHardwareBF16Dot(t *testing.T) {
	if !residentBF16DotSupported {
		t.Skip("hardware BF16 dot products unavailable")
	}
	const k, n = 6, 32
	weights := make([]uint16, k*n)
	for tile := range n / 16 {
		for feature := range k {
			for col := range 16 {
				bits := uint16(0x3f80 + 128*(tile+feature+col)%512)
				weights[tile*k*16+feature*16+col] = bits
			}
		}
	}
	packed := prepareResidentBF16Dot(weights, k, n)
	if len(packed) != len(weights) {
		t.Fatal("hardware layout was not prepared")
	}
	x := []float32{1 + 1.0/1024, -2, 4, 8, -16, 32}
	rounded := residentBF16DotInput(x)
	want := make([]float32, n)
	got := make([]float32, n)
	for tile := range n / 16 {
		reference := slices.Clone(x)
		reference[0] = 1
		checkpointBF16Tile1x16AVX512(&reference[0], &weights[tile*k*16], &want[tile*16], k, k, n)
	}
	residentBF16DotProduct(rounded, packed, got, k, 0, n/16)
	if !slices.Equal(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestResidentHardwareBF16DotBatch(t *testing.T) {
	if !residentBF16DotSupported {
		t.Skip("hardware BF16 dot products unavailable")
	}
	const k, n, m = 66, 64, 7
	weights := make([]uint16, k*n)
	for i := range weights {
		weights[i] = uint16(0x3e00 + i%377)
	}
	packed := prepareResidentBF16Dot(weights, k, n)
	input := make([]float32, m*k)
	for i := range input {
		input[i] = float32((i*15)%19-9) / 113
	}
	rounded := residentBF16DotInput(input)
	want := make([]float32, m*n)
	got := make([]float32, m*n)
	for row := range m {
		residentBF16DotProduct(rounded[row*k/2:], packed, want[row*n:], k, 0, n/16)
	}
	residentBF16DotBatch(rounded, packed, got, m, n, k)
	if !slices.Equal(got, want) {
		t.Fatal("hardware BF16 batch differs from the individual rows")
	}
}
