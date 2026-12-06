package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestBF16NativeDecodeMatchesPortableBits(t *testing.T) {
	const n, k = 17, 12
	raw := make([]byte, n*k*2)
	for col := range n {
		for feature := range k {
			bits := uint16(0x3f00 + col + feature)
			if col%5 == 0 && feature == 3 {
				bits = 0x7fc0 + uint16(col)
			}
			binary.LittleEndian.PutUint16(raw[(col*k+feature)*2:], bits)
		}
	}
	x := make([]float32, k)
	for i := range x {
		x[i] = float32(i-5) / 8
	}

	got := make([]float32, n)
	if !bf16DecodeNative(x, raw, got) {
		t.Fatal("BF16 decode did not use the ARM64 kernel")
	}
	for col, actual := range got {
		want := float32(dotBF16Row(x, raw[col*k*2:][:k*2]))
		if math.Float32bits(actual) != math.Float32bits(want) {
			t.Fatalf("column %d: got bits %08x, want %08x", col, math.Float32bits(actual), math.Float32bits(want))
		}
	}
}
