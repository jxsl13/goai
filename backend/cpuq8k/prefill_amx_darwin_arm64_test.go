//go:build cgo

package cpuq8k_test

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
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
	provider := uploader(t)
	var handles []backend.ResidentWeight
	var projected []*tensor.Tensor
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		raw, err := gguf.Quantize(weights, qt)
		if err != nil {
			t.Fatal(err)
		}
		resident, err := provider.UploadQuant(raw, uint32(qt), n, k)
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
		handles = append(handles, resident)
		projected = append(projected, got)
	}
	t.Run("shared activation", func(t *testing.T) {
		group, ok := provider.(backend.ResidentQuantMatMulGrouper)
		if !ok {
			t.Skip("CPUQ8K backend does not support grouped projections")
		}
		out, ran, err := group.QMatMulResidentGroup(x, handles)
		if err != nil || !ran {
			t.Fatalf("AMX group did not run: %v", err)
		}
		for i, want := range projected {
			if !slices.Equal(out[i].Storage().F32(), want.Storage().F32()) {
				t.Fatalf("grouped projection %d changed the logits", i)
			}
		}
		long := tensor.New(tensor.F32, tensor.Shape{513, k})
		if _, ran, err := group.QMatMulResidentGroup(long, handles); ran || err != nil {
			t.Fatalf("long prompt did not fall back to independent projections: %v", err)
		}
	})
}
