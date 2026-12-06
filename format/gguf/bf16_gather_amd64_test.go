package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestBF16RawGatherMatchesScalar(t *testing.T) {
	if !rawBF16GatherAvailable {
		t.Skip("AVX-512 gather unavailable")
	}
	for _, k := range []int{2, 4, 17, 136} {
		const n = 21
		input, output := make([]float32, k), make([]float32, n)
		raw := make([]byte, n*k*2)
		for i := range input {
			input[i] = float32((i*37)%109-54) / 17
		}
		for i := range n * k {
			v := float32((i*31)%89-44) / 19
			binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(v)>>16))
		}
		for _, bits := range []uint16{0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc4} {
			binary.LittleEndian.PutUint16(raw[2*(k-1):], bits)
			if !bf16DecodeGather(input, raw, output) {
				t.Fatal("gather path declined valid input")
			}
			for i, got := range output {
				want := float32(dotBF16Row(input, raw[i*2*k:(i+1)*2*k]))
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("width %d, output %d, weight bits %04x: got %08x, want %08x", k, i, bits, math.Float32bits(got), math.Float32bits(want))
				}
			}
		}
	}
}
