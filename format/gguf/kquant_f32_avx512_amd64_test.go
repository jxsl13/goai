//go:build goexperiment.simd

package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestKQuantAVX512F32Prefill(t *testing.T) {
	const n, k = 160, 256
	if !rawBF16GatherAvailable && !rawBF16ContiguousAVX512Available {
		t.Skip("requires qualified AVX-512")
	}
	matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	for _, qt := range []QuantType{Q4_K, Q6_K} {
		raw, err := Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		rowBytes, err := byteSize(uint32(qt), k)
		if err != nil {
			t.Fatal(err)
		}
		decode := func(dst []float32, row int) {
			data := raw[row*rowBytes:][:rowBytes]
			if qt == Q4_K {
				dequantQ4_KInto(dst, data)
			} else {
				dequantQ6_KInto(dst, data)
			}
		}
		for _, rows := range []int{32, 64, 65, 128, 256, 257, 384, 512, 513} {
			t.Run(fmt.Sprintf("%v/%d", qt, rows), func(t *testing.T) {
				x := tensor.New(tensor.F32, tensor.Shape{rows, k})
				data := x.Storage().F32()
				for i := range data {
					data[i] = float32(math.Cos(float64(i) * .89))
				}
				output := make([]float32, rows*n)
				if !quantDecodeAVX512F32(data, output, rows, n, k, decode) {
					t.Fatal("declined supported matrix")
				}
				exact, err := QMatMul(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				for i, want := range exact.Storage().F32() {
					if diff := math.Abs(float64(output[i] - want)); diff > 2e-5*max(1, math.Abs(float64(want))) {
						t.Fatalf("output %d: SIMD %v, exact %v", i, output[i], want)
					}
				}

				data[(rows-1)*k] = math.Float32frombits(0x7fc01234)
				fallback, err := QMatMulF32(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				exact, err = QMatMul(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.EqualFunc(fallback.Storage().F32(), exact.Storage().F32(), func(a, b float32) bool {
					return math.Float32bits(a) == math.Float32bits(b)
				}) {
					t.Fatal("nonfinite product differs from the exact fallback")
				}
			})
		}
	}
}
