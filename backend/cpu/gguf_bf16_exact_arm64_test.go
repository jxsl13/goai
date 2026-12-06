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
	input := tensor.New(tensor.F32, tensor.Shape{4, k})
	for row := range 4 {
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
	equalBits := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), equalBits) {
		t.Fatal("resident exceptional-value bits differ from the portable product")
	}
}
