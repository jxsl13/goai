//go:build bf16resident

package cpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentBF16ExactMatchesExceptionalBits(t *testing.T) {
	const n, k = 16, 3
	weights := tensor.New(tensor.BF16, tensor.Shape{n, k})
	for col := range n {
		row := weights.Storage().U16()[col*k:][:k]
		copy(row, []uint16{0x3f80 + uint16(col), 0x4000, 0x8000})
		if col%2 == 0 {
			row[1] = 0x7fc0 + uint16(col)
		}
	}
	raw, err := gguf.Quantize(weights, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	handle, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	equalBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	for _, rows := range []int{4, 16} {
		input := tensor.New(tensor.F32, tensor.Shape{rows, k})
		for row := range rows {
			copy(input.Storage().F32()[row*k:], []float32{float32(row + 1), -0.5, 2})
		}
		input.Storage().F32()[0] = math.Float32frombits(0x7fc01234)
		input.Storage().F32()[k] = float32(math.Inf(1))
		input.Storage().F32()[2*k] = float32(math.Copysign(0, -1))
		want, err := gguf.QMatMul(input, raw, gguf.BF16, n, k)
		if err != nil {
			t.Fatal(err)
		}
		got, err := handle.QMatMul(input)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), equalBits) {
			t.Fatalf("resident exceptional-value bits differ from the portable product for %d rows", rows)
		}
	}
}

func TestResidentBF16ExactWideRows(t *testing.T) {
	const n, k = 160, 132
	weights := tensor.New(tensor.BF16, tensor.Shape{n, k})
	for i := range n * k {
		weights.Storage().U16()[i] = uint16(0x3900 + (i*37)%1024)
	}
	raw, err := gguf.Quantize(weights, gguf.BF16)
	if err != nil {
		t.Fatal(err)
	}
	handle, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
	if err != nil {
		t.Fatal(err)
	}
	defer handle.Close()
	equalBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	for _, rows := range []int{16, 24, 32, 33, 64, 96, 128, 192, 255, 256, 257, 272, 384, 512, 513} {
		input := tensor.New(tensor.F32, tensor.Shape{rows, k})
		for i := range rows * k {
			input.Storage().F32()[i] = float32((i*31)%257-128) / 129
		}
		for _, nonfinite := range []bool{false, true} {
			if nonfinite {
				input.Storage().F32()[(rows-1)*k] = math.Float32frombits(0xffc31234)
			}
			want, err := gguf.QMatMul(input, raw, gguf.BF16, n, k)
			if err != nil {
				t.Fatal(err)
			}
			got, err := handle.QMatMul(input)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), equalBits) {
				t.Fatalf("resident result differs from the raw product for %d rows (nonfinite=%t)", rows, nonfinite)
			}
		}
	}
}
