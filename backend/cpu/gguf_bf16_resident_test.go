//go:build (goexperiment.simd && (arm64 || amd64)) || ((arm64 || amd64) && bf16resident)

package cpu

import (
	"encoding/binary"
	"errors"
	"math"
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

func TestResidentBF16ProjectionBound(t *testing.T) {
	if !bf16CheckpointSupported {
		t.Skip("packed BF16 projection instructions unavailable")
	}
	const k, n = 8, 32
	for _, tc := range []struct {
		name   string
		weight float32
		want   bool
	}{
		{"finite", 2, true},
		{"positive infinity", float32(math.Inf(1)), false},
		{"negative infinity", float32(math.Inf(-1)), false},
		{"NaN", math.Float32frombits(0x7fc00000), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := make([]byte, 2*k*n)
			binary.LittleEndian.PutUint16(raw, uint16(math.Float32bits(tc.weight)>>16))
			weight, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
			if err != nil {
				t.Fatal(err)
			}
			defer weight.Close()
			w := weight.(*residentBF16Weight)
			clear(raw)
			if got := w.CanBoundF32Projection(1, k, n); got != tc.want {
				t.Fatalf("bound accepted = %v, want %v", got, tc.want)
			}
			if !tc.want && w.CanBoundF32Projection(0, k, n) {
				t.Fatal("an exceptional weight was accepted with a zero input")
			}
			if w.CanBoundF32Projection(math.MaxFloat32, k, n) ||
				w.CanBoundF32Projection(1, k-1, n) ||
				w.CanBoundF32Projection(1, k, n+1) {
				t.Fatal("an overflowing or mismatched projection was accepted")
			}
			if err := w.Close(); err != nil {
				t.Fatal(err)
			}
			if w.CanBoundF32Projection(1, k, n) {
				t.Fatal("a closed projection was accepted")
			}
		})
	}
}
