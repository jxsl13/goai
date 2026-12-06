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

func TestBF16RawGatherBatchMatchesScalar(t *testing.T) {
	if !rawBF16GatherAvailable {
		t.Skip("AVX-512 gather unavailable")
	}
	const k, n = 137, 21
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*37)%109-54) / 17
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	for _, rows := range []int{2, 3, 4, 7, 8, 9, 16, 17, 24, 31, 32, 47, 48, 63, 64, 96, 127, 128, 192, 255, 256} {
		input, output := make([]float32, rows*k), make([]float32, rows*n)
		for i := range input {
			input[i] = float32((i*31)%89-44) / 19
		}
		if !bf16DecodeGatherBatch(input, raw, output, rows, n, k) {
			t.Fatal("gather path declined valid input")
		}
		for r := range rows {
			for col := range n {
				want := float32(dotBF16Row(input[r*k:(r+1)*k], raw[col*2*k:(col+1)*2*k]))
				got := output[r*n+col]
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("batch %d, row %d, col %d: got %08x, want %08x", rows, r, col, math.Float32bits(got), math.Float32bits(want))
				}
			}
		}
		input[(rows-1)*k+7] = math.Float32frombits(0xffc31234)
		if bf16DecodeGatherBatch(input, raw, output, rows, n, k) {
			t.Fatal("gather path accepted a NaN result")
		}
	}
}
