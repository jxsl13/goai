package gguf

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestBF16TransientPanelMatchesScalar(t *testing.T) {
	if !rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available {
		t.Skip("raw BF16 AVX-512 unavailable")
	}
	const k, n = 136, 137
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*37)%109-54) / 17
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	for _, rows := range []int{64, 96, 128, 256} {
		in, out := make([]float32, rows*k), make([]float32, rows*n)
		for i := range in {
			in[i] = float32((i*31)%89-44) / 19
		}
		if !bf16DecodePackedAVX512(in, raw, out, rows, n, k) {
			t.Fatalf("declined eligible shape with %d rows", rows)
		}
		for r := range rows {
			for c := range n {
				got := math.Float32bits(out[r*n+c])
				want := math.Float32bits(float32(dotBF16Row(in[r*k:][:k], raw[c*k*2:][:2*k])))
				if got != want {
					t.Fatalf("%d rows at (%d,%d) = %08x, want %08x", rows, r, c, got, want)
				}
			}
		}
	}
}

func TestBF16LongAVXMatchesScalar(t *testing.T) {
	if !rawBF16AVX2Available && !rawBF16GatherAvailable {
		t.Skip("raw BF16 AVX unavailable")
	}
	const k, n = 136, 137
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*37)%109-54) / 17
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	for _, rows := range []int{257, 272, 384, 512, 513} {
		in, out := make([]float32, rows*k), make([]float32, rows*n)
		for i := range in {
			in[i] = float32((i*31)%89-44) / 19
		}
		if !bf16DecodeLongAVX(in, raw, out, rows, n, k) {
			t.Fatalf("declined eligible shape with %d rows", rows)
		}
		for r := range rows {
			for c := range n {
				got := math.Float32bits(out[r*n+c])
				want := math.Float32bits(float32(dotBF16Row(in[r*k:][:k], raw[c*k*2:][:2*k])))
				if got != want {
					t.Fatalf("%d rows at (%d,%d) = %08x, want %08x", rows, r, c, got, want)
				}
			}
		}
	}
}
