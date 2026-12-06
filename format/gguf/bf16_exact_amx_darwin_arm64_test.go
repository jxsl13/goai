package gguf

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
)

func TestBF16AMXExactPrefill(t *testing.T) {
	if !bf16amx.Eligible(32, 513, 132) {
		t.Skip("AMX exact prefill requires physical M2")
	}
	const n, k = 513, 132
	for _, m := range []int{16, 17, 24, 31, 32, 33, 48, 63, 64, 96, 128, 192, 255, 256, 257, 272, 384, 512, 513} {
		raw := make([]byte, n*k*2)
		for i := range n * k {
			bits := uint16(0x3900 + (i*37)%1400)
			if i%2 == 0 {
				bits |= 0x8000
			}
			binary.LittleEndian.PutUint16(raw[2*i:], bits)
		}
		in, out := make([]float32, m*k), make([]float32, m*n)
		for i := range in {
			in[i] = float32((i*31)%257-128) / 129
		}
		in[0] = math.Float32frombits(0x7fc01234)
		in[(m-1)*k] = math.Float32frombits(0xffc31234)
		if !bf16DecodeExactAMX(in, raw, out, m, n, k) {
			t.Fatal("declined eligible shape")
		}
		for row := range m {
			for col := range n {
				got := math.Float32bits(out[row*n+col])
				want := math.Float32bits(float32(dotBF16Row(in[row*k:][:k], raw[col*2*k:][:2*k])))
				if got != want {
					t.Fatalf("%d rows at (%d,%d) got %08x, want %08x", m, row, col, got, want)
				}
			}
		}
	}
}
