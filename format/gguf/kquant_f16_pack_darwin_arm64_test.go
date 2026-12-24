//go:build cgo

package gguf

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestKQuantDirectHalfPanels(t *testing.T) {
	const columns, n, k = 32, 64, 5632
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Sin(float64(i) * .97))
	}
	tests := []struct {
		quant  QuantType
		pack   func([]uint16, []byte, int, int, int, bool)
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
		panel := make([]uint16, columns*k)
		unbanded := make([]uint16, columns*k)
		row := tensor.New(tensor.F32, tensor.Shape{k})
		for start := 0; start < n; start += columns {
			tc.pack(panel, raw, k, rowBytes, start, true)
			tc.pack(unbanded, raw, k, rowBytes, start, false)
			if !slices.Equal(panel, unbanded) {
				t.Fatalf("format %v column %d: feature bands changed the panel", tc.quant, start)
			}
			for column := range columns {
				offset := (start + column) * rowBytes
				tc.decode(row.Storage().F32(), raw[offset:][:rowBytes])
				expected := row.Cast(tensor.F16).Storage().U16()
				lane := 2*(column%16) + column/16
				for feature, want := range expected {
					if got := panel[feature*columns+lane]; got != want {
						t.Fatalf("format %v feature %d column %d: got %04x want %04x", tc.quant, feature, start+column, got, want)
					}
				}
			}
		}
	}
}

func TestKQuantHalfGroupMatchesSingleProjections(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("requires physical M2 AMX")
	}
	const k = 256
	var weights [3]QuantTensor
	for i, n := range [3]int{128, 256, 160} {
		qt := [3]QuantType{Q4_K, Q6_K, Q4_K}[i]
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for j := range w.Storage().F32() {
			w.Storage().F32()[j] = float32(math.Sin(float64(j+i) * 0.97))
		}
		raw, err := Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		weights[i] = QuantTensor{Data: raw, GGType: uint32(qt), Shape: w.Shape()}
	}
	for _, shape := range [][2]int{{65, 2}, {513, 3}} {
		m, count := shape[0], shape[1]
		x := tensor.New(tensor.F32, tensor.Shape{m, k})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(math.Cos(float64(i) * 0.81))
		}
		out, ok := QMatMulF32Group(x, weights[:count])
		if !ok {
			t.Fatalf("declined eligible group with %d rows and %d projections", m, count)
		}
		into := make([][]float32, count)
		for i, w := range weights[:count] {
			into[i] = make([]float32, m*w.Shape[0])
		}
		if !QMatMulF32GroupInto(into, x, weights[:count]) {
			t.Fatalf("declined caller-owned results with %d rows", m)
		}
		for i := range into {
			if !slices.Equal(into[i], out[i].Storage().F32()) {
				t.Fatalf("caller-owned results of projection %d differ", i)
			}
		}
		into[0] = into[0][1:]
		if QMatMulF32GroupInto(into, x, weights[:count]) {
			t.Fatal("accepted a short result buffer")
		}
		for i, w := range weights[:count] {
			want, err := QMatMulF32(x, w.Data, QuantType(w.GGType), w.Shape[0], k)
			if err != nil {
				t.Fatal(err)
			}
			equal := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			if !slices.EqualFunc(out[i].Storage().F32(), want.Storage().F32(), equal) {
				t.Fatalf("group with %d rows changed projection %d", m, i)
			}
		}
		x.Storage().F32()[0] = float32(math.NaN())
		if out, ok := QMatMulF32Group(x, weights[:count]); ok || out[0] != nil {
			t.Fatal("group accepted a nonfinite result")
		}
	}
}
