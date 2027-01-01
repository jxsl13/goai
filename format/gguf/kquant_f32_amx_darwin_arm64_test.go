//go:build goexperiment.simd

package gguf

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestKQuantAMXF32Prefill(t *testing.T) {
	if !bf16amx.Eligible(32, 160, 256) {
		t.Skip("requires physical M2 AMX")
	}
	t.Run("short", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 512, []int{16, 17, 31})
	})
	t.Run("standard", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 256, []int{32, 63, 128, 257, 513, 33, 31})
	})
	t.Run("partial", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 6656, []int{2, 3, 4, 8, 15})
	})
	t.Run("wide", func(t *testing.T) {
		checkKQuantAMXF32Prefill(t, 8960, []int{257})
	})
}

func checkKQuantAMXF32Prefill(t *testing.T, k int, batches []int) {
	t.Helper()
	const n = 160
	matrix := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range matrix.Storage().F32() {
		matrix.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	for _, qt := range []QuantType{Q4_K, Q6_K, Q5_0} {
		raw, err := Quantize(matrix, qt)
		if err != nil {
			t.Fatal(err)
		}
		rowBytes, err := byteSize(uint32(qt), k)
		if err != nil {
			t.Fatal(err)
		}
		unpack := quantRowDecoder(qt)
		decode := func(dst []float32, row int) {
			unpack(dst, raw[row*rowBytes:][:rowBytes])
		}
		for _, rows := range batches {
			t.Run(fmt.Sprintf("%v/%d", qt, rows), func(t *testing.T) {
				x := tensor.New(tensor.F32, tensor.Shape{rows, k})
				data := x.Storage().F32()
				for i := range data {
					data[i] = float32(math.Cos(float64(i) * .89))
				}
				output := make([]float32, rows*n)
				if !quantDecodeAMXF32(data, output, rows, n, k, decode) {
					t.Fatal("declined supported matrix")
				}
				exact, err := QMatMul(x, raw, qt, n, k)
				if err != nil {
					t.Fatal(err)
				}
				if qt == Q5_0 {
					fast, err := QMatMulF32(x, raw, qt, n, k)
					if err != nil {
						t.Fatal(err)
					}
					if !slices.Equal(fast.Storage().F32(), output) {
						t.Fatal("Q5_0 skipped the FP32 tile")
					}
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
