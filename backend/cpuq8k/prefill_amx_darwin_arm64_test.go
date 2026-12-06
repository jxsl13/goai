//go:build q8k && cgo && goexperiment.simd && amxhalf

package cpuq8k_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func TestPreparedAMXHalfPrefill(t *testing.T) {
	const rows, n, k = 64, 128, 256
	if !bf16amx.Eligible(rows, n, k) {
		t.Skip("requires physical M2 AMX")
	}
	x := tensor.New(tensor.F32, tensor.Shape{rows, k})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .63))
	}
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range weights.Storage().F32() {
		weights.Storage().F32()[i] = float32(math.Cos(float64(i) * .89))
	}
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		raw, err := gguf.Quantize(weights, qt)
		if err != nil {
			t.Fatal(err)
		}
		resident, err := uploader(t).UploadQuant(raw, uint32(qt), n, k)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = resident.Close() })
		want, err := gguf.QMatMulF32(x, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		exact, err := gguf.QMatMul(x, raw, qt, n, k)
		if err != nil {
			t.Fatal(err)
		}
		if slices.Equal(want.Storage().F32(), exact.Storage().F32()) {
			t.Fatalf("format %v: fixture did not exercise half rounding", qt)
		}
		got, err := resident.QMatMul(x)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
			t.Fatalf("format %v: CPUQ8K prefill differs from the AMX half path", qt)
		}
	}
}
