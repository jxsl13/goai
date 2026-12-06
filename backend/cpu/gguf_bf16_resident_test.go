//go:build (goexperiment.simd && (arm64 || amd64)) || (arm64 && bf16resident)

package cpu

import (
	"errors"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentBF16WeightUsesOwnedSnapshot(t *testing.T) {
	if !bf16CheckpointSupported {
		t.Skip("packed BF16 projection instructions unavailable")
	}
	const n, k = 32, 23
	weights := tensor.New(tensor.F32, tensor.Shape{n, k})
	for i := range weights.Numel() {
		weights.Storage().F32()[i] = float32(i%15-7) / 4
	}
	raw, err := gguf.Quantize(weights, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	input := tensor.New(tensor.F32, tensor.Shape{129, k})
	for i := range input.Numel() {
		input.Storage().F32()[i] = float32(i%7-3) / 4
	}

	handle, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	reference := slices.Clone(raw)
	clear(raw)
	for _, rows := range []int{0, 1, 2, 3, 4, 6, 8, 9, 128} {
		view, err := input.Slice(0, 1, rows+1)
		if err != nil {
			t.Fatal(err)
		}
		want, err := gguf.QMatMul(view, reference, gguf.BF16, n, k)
		if err != nil {
			t.Fatal(err)
		}
		got, err := handle.QMatMul(view)
		if err != nil {
			t.Fatal(err)
		}
		if !got.Shape().Equal(want.Shape()) || !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
			t.Fatalf("rows %d: resident result differs from the portable BF16 product", rows)
		}
	}
	for range 2 {
		if err := handle.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := handle.QMatMul(input); err == nil {
		t.Fatal("closed BF16 weight accepted a product")
	}
	if _, err := std.UploadQuant(raw, uint32(gguf.Q8_0), n, k); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("non-BF16 weight returned %v", err)
	}
}
