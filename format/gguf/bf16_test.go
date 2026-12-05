package gguf

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestBF16GGUFRoundTripAndMatMul(t *testing.T) {
	weights := tensor.New(tensor.BF16, tensor.Shape{2, 3})
	words := []uint16{0x3f80, 0xc000, 0x3f00, 0x4080, 0xbf80, 0x4000}
	copy(weights.Storage().U16(), words)
	file := &File{Version: 3, Tensors: map[string]*tensor.Tensor{"weights": weights}}
	var buf bytes.Buffer
	if err := WriteQuantized(&buf, file, map[string]QuantType{"weights": BF16}); err != nil {
		t.Fatal(err)
	}
	dense, err := Read(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	compact, err := ReadRaw(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	raw := compact.Tensors["weights"]
	if raw.GGType != uint32(BF16) || len(raw.Data) != 2*len(words) {
		t.Fatalf("unexpected compact tensor type %d or size %d", raw.GGType, len(raw.Data))
	}
	want := make([]float32, len(words))
	for i, word := range words {
		want[i] = math.Float32frombits(uint32(word) << 16)
	}
	if got := dense.Tensors["weights"].Storage().F32(); !slices.Equal(got, want) {
		t.Fatalf("Read got %v, want %v", got, want)
	}
	dq, err := Dequantize(raw.Data, BF16, len(words))
	if err != nil || !slices.Equal(dq.Storage().F32(), want) {
		t.Fatalf("Dequantize got %v with error %v", dq, err)
	}

	input := tensor.New(tensor.F32, tensor.Shape{9, 3})
	copy(input.Storage().F32(), []float32{
		1, 2, 4, -1, 2, 3, 1, 1, 1, 4, 0, -2, 0, -1, 0,
		1, -1, 0, -1, 0, 1, 0, 2, 1, 0, 0, 2,
	})
	out, err := QMatMul(input, raw.Data, BF16, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := out.Storage().F32(), []float32{-1, 10, -3.5, 0, -0.5, 5, 3, 12, 2, 1, 3, 5, -0.5, -2, -3.5, 0, 1, 4}; !slices.Equal(got, want) {
		t.Fatalf("QMatMul got %v, want %v", got, want)
	}

	for _, rows := range []int{1, 2, 4, 8} {
		short, err := input.Slice(0, 0, rows)
		if err != nil {
			t.Fatal(err)
		}
		product, err := QMatMul(short, raw.Data, BF16, 2, 3)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := product.Storage().F32(), out.Storage().F32()[:2*rows]; !slices.Equal(got, want) {
			t.Fatalf("%d-row QMatMul got %v, want %v", rows, got, want)
		}
	}
}
