package gguf

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestBF16CompletePromptRange(t *testing.T) {
	if !rawBF16GatherAvailable && !rawBF16AVX2Available {
		t.Skip("raw BF16 vector path unavailable")
	}
	const k, n = 136, 257
	raw := make([]byte, n*k*2)
	for i := range n * k {
		value := float32((i*37)%109-54) / 17
		binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(value)>>16))
	}
	for m := 1; m <= 64; m++ {
		x := tensor.New(tensor.F32, tensor.Shape{m, k})
		input := x.Storage().F32()
		for i := range input {
			input[i] = float32((i*31)%89-44) / 19
		}
		y, err := QMatMul(x, raw, BF16, n, k)
		if err != nil {
			t.Fatal(err)
		}
		output := y.Storage().F32()
		for row := range m {
			for col := range n {
				want := float32(dotBF16Row(input[row*k:][:k], raw[col*2*k:][:2*k]))
				if got := output[row*n+col]; math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("%d rows, cell [%d,%d]: got %08x, want %08x", m, row, col, math.Float32bits(got), math.Float32bits(want))
				}
			}
		}
	}
}
