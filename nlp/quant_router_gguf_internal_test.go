package nlp

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestDecodeRouterWeights(t *testing.T) {
	const rows, cols = 19, 33
	f32 := make([]byte, rows*cols*4)
	f16 := make([]byte, rows*cols*2)
	for i := range rows * cols {
		binary.LittleEndian.PutUint32(f32[4*i:], math.Float32bits(float32(i)-7))
		binary.LittleEndian.PutUint16(f16[2*i:], uint16(i*97))
	}
	binary.LittleEndian.PutUint32(f32, 0x7fc00123)
	binary.LittleEndian.PutUint32(f32[4:], 0x80000000)
	blocks := make([]byte, 2*34)
	for i := range blocks {
		blocks[i] = byte(i * 7)
	}
	for name, q := range map[string]gguf.QuantTensor{
		"float32":          {GGType: 0, Shape: tensor.Shape{rows, cols}, Data: f32},
		"float16":          {GGType: 1, Shape: tensor.Shape{rows, cols}, Data: f16},
		"bfloat16":         {GGType: uint32(gguf.BF16), Shape: tensor.Shape{rows, cols}, Data: f16},
		"quantized rows":   {GGType: uint32(gguf.Q8_0), Shape: tensor.Shape{2, 32}, Data: blocks},
		"block spans rows": {GGType: uint32(gguf.Q8_0), Shape: tensor.Shape{4, 16}, Data: blocks},
		"trailing data":    {GGType: 0, Shape: tensor.Shape{2, 5}, Data: f32},
		"empty":            {GGType: 0, Shape: tensor.Shape{0, 3}},
	} {
		t.Run(name, func(t *testing.T) {
			q.Data = append([]byte(nil), q.Data...)
			want, err := q.Dequantize()
			if err != nil {
				t.Fatal(err)
			}
			got, err := decodeRouterWeights(q)
			if err != nil {
				t.Fatal(err)
			}
			clear(q.Data)
			rows, cols := q.Shape[0], q.Shape[1]
			if got.Dtype() != tensor.F32 || !got.Shape().Equal(tensor.Shape{cols, rows}) || !got.IsContiguous() {
				t.Fatalf("unexpected router layout: %v %v %v", got.Dtype(), got.Shape(), got.Strides())
			}
			data := got.Storage().F32()
			for i, v := range want.Storage().F32() {
				if math.Float32bits(data[(i%cols)*rows+i/cols]) != math.Float32bits(v) {
					t.Fatalf("incorrect bits at source position %d", i)
				}
			}
		})
	}
	for _, q := range []gguf.QuantTensor{
		{Shape: tensor.Shape{2}},
		{Shape: tensor.Shape{4, -1}},
		{Shape: tensor.Shape{math.MaxInt, 2}},
		{Shape: tensor.Shape{2, 5}, Data: f32[:39]},
	} {
		if _, err := decodeRouterWeights(q); err == nil {
			t.Fatalf("accepted malformed router with shape %v and %d bytes", q.Shape, len(q.Data))
		}
	}
}
