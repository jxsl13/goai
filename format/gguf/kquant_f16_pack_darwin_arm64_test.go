//go:build cgo

package gguf

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestKQuantDirectHalfPanels(t *testing.T) {
	const n, k = 32, 768
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Sin(float64(i) * .97))
	}
	tests := []struct {
		quant  QuantType
		pack   func([]uint16, []byte, int, int, int)
		decode func([]float32, []byte)
	}{
		{Q4_K, packQ4KPanelF16, dequantQ4_KIntoScalar},
		{Q6_K, packQ6KPanelF16, dequantQ6_KInto},
	}
	for _, tc := range tests {
		raw, err := Quantize(w, tc.quant)
		if err != nil {
			t.Fatal(err)
		}
		if tc.quant == Q4_K {
			// Cover distinct scales and minima in every column, including
			// the high bits split across the last four sub-blocks.
			rng := rand.New(rand.NewPCG(17, 256))
			scales := [...]uint16{0, 0x0001, 0x03ff, 0x0400, 0x3555, 0x3c00, 0x7bff, 0x8000, 0x8800, 0xb555}
			for start := 0; start < len(raw); start += q4kBlockSize {
				header := raw[start:][:16]
				for i := 4; i < len(header); i++ {
					header[i] = byte(rng.Uint32())
				}
				binary.LittleEndian.PutUint16(header, scales[rng.IntN(len(scales))])
				binary.LittleEndian.PutUint16(header[2:], scales[rng.IntN(len(scales))])
			}
		}
		rowBytes, err := byteSize(uint32(tc.quant), k)
		if err != nil {
			t.Fatal(err)
		}
		panel := make([]uint16, n*k)
		tc.pack(panel, raw, k, rowBytes, 0)
		row := tensor.New(tensor.F32, tensor.Shape{k})
		for column := 0; column < n; column++ {
			tc.decode(row.Storage().F32(), raw[column*rowBytes:][:rowBytes])
			expected := row.Cast(tensor.F16).Storage().U16()
			lane := 2*(column%16) + column/16
			for feature, want := range expected {
				if got := panel[feature*n+lane]; got != want {
					t.Fatalf("format %v feature %d column %d: got %04x want %04x", tc.quant, feature, column, got, want)
				}
			}
		}
	}
}
