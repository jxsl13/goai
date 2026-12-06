package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestBF16ContiguousBatchMatchesScalar(t *testing.T) {
	if !rawBF16AVX2Available {
		t.Skip("contiguous BF16 AVX2 backend unavailable")
	}
	const k, n = 136, 1025
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*37)%109-54) / 17
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	for _, rows := range []int{1, 2, 3, 4, 7, 8, 9, 16, 17, 24, 31, 32, 47, 48, 63, 64, 96, 127, 128, 192, 255, 256} {
		input, output := make([]float32, rows*k), make([]float32, rows*n)
		for i := range input {
			input[i] = float32((i*31)%89-44) / 19
		}
		if !bf16DecodeAVX2(input, raw, output, rows) {
			t.Fatalf("declined a %d-row matrix", rows)
		}
		for row := range rows {
			for col := range n {
				want := float32(dotBF16Row(input[row*k:][:k], raw[col*2*k:][:2*k]))
				if got := output[row*n+col]; math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("%d rows, cell [%d,%d]: got %08x, want %08x", rows, row, col,
						math.Float32bits(got), math.Float32bits(want))
				}
			}
		}
	}
}
