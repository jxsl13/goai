package gguf

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestShortProjectionMatchesOrderedDots(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("M2 dispatch")
	}
	rng := rand.New(rand.NewPCG(2450, 64))
	const n, k = 516, 514
	weights := make([]float32, n*k)
	for i := range weights {
		weights[i] = rng.Float32()*2 - 1
	}
	decode := func(dst []float32, row int) { copy(dst, weights[row*k:][:k]) }
	for _, m := range []int{2, 3, 4, 5, 7, 8, 11, 15} {
		in, out := make([]float32, m*k), make([]float32, m*n)
		for i := range in {
			in[i] = rng.Float32()*2 - 1
		}
		if !quantDecodeShort(Q4_K, in, out, m, n, k, decode) {
			t.Fatalf("shape %d rejected", m)
		}
		for i := range m {
			for j := range n {
				var sum float64
				for a, w := range weights[j*k:][:k] {
					sum += float64(in[i*k+a]) * float64(w)
				}
				if math.Float32bits(out[i*n+j]) != math.Float32bits(float32(sum)) {
					t.Fatalf("m=%d row %d col %d: got %g want %g", m, i, j, out[i*n+j], float32(sum))
				}
			}
		}
	}
}

func TestShortProjectionDispatch(t *testing.T) {
	for _, tc := range []struct {
		qt      QuantType
		m, n, k int
	}{
		{Q4_K, 1, 512, 512}, {Q4_K, 16, 512, 512}, {Q4_K, 4, 511, 512},
		{Q4_K, 4, 514, 512}, {Q4_K, 4, 512, 513}, {Q4_K, 4, 2052, 512},
		{Q4_K, 4, 512, 2050}, {F32, 4, 512, 512},
	} {
		if quantDecodeShort(tc.qt, nil, nil, tc.m, tc.n, tc.k, nil) {
			t.Fatalf("unexpected dispatch for %+v", tc)
		}
	}
	if !bf16amx.Available() {
		t.Skip("M2 dispatch")
	}
	in := make([]float32, 2*512)
	in[9] = math.Float32frombits(0x7fc00123)
	if quantDecodeShort(Q4_K, in, make([]float32, 2*512), 2, 512, 512, func(w []float32, _ int) { clear(w) }) {
		t.Fatal("NaN output did not fall back")
	}
}

func TestShortProjectionQuantizedRows(t *testing.T) {
	if !bf16amx.Available() {
		t.Skip("M2 dispatch")
	}
	const m, n, k = 5, 516, 768
	rng := rand.New(rand.NewPCG(2450, 3))
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range weights.Storage().F32() {
		weights.Storage().F32()[i] = rng.Float32()*2 - 1
	}
	input := tensor.New(tensor.F32, tensor.Shape{m + 1, k})
	for i := range input.Storage().F32() {
		input.Storage().F32()[i] = rng.Float32()*2 - 1
	}
	view, err := input.Slice(0, 1, m+1)
	if err != nil {
		t.Fatal(err)
	}
	for _, qt := range []QuantType{Q4_K, Q5_K, Q5_0, Q8_0} {
		raw, err := Quantize(weights, qt)
		if err != nil {
			t.Fatal(err)
		}
		mapped := QuantTensor{GGType: uint32(qt), Shape: weights.Shape(), Data: raw}
		dense, err := mapped.Dequantize()
		if err != nil {
			t.Fatal(err)
		}
		got, err := QMatMul(view, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		for row := range m {
			x := input.Storage().F32()[(row+1)*k:][:k]
			for col := range n {
				var sum float64
				for f, w := range dense.Storage().F32()[col*k:][:k] {
					sum += float64(x[f]) * float64(w)
				}
				v := got.Storage().F32()[row*n+col]
				if math.Float32bits(v) != math.Float32bits(float32(sum)) {
					t.Fatalf("quant %v row %d column %d: got %g want %g", qt, row, col, v, float32(sum))
				}
			}
		}
	}
}
