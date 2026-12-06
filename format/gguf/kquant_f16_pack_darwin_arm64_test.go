//go:build goexperiment.simd && amxhalf

package gguf

import (
	"math"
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
		{Q4_K, packQ4KPanelF16, dequantQ4_KInto},
		{Q6_K, packQ6KPanelF16, dequantQ6_KInto},
	}
	for _, tc := range tests {
		raw, err := Quantize(w, tc.quant)
		if err != nil {
			t.Fatal(err)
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
			for feature, want := range expected {
				if got := panel[feature*n+column]; got != want {
					t.Fatalf("format %v feature %d column %d: got %04x want %04x", tc.quant, feature, column, got, want)
				}
			}
		}
	}
}
