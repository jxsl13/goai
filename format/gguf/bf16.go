package gguf

import (
	"encoding/binary"
	"math"

	"github.com/jxsl13/goai/tensor"
)

func dequantBF16(shape tensor.Shape, raw []byte) *tensor.Tensor {
	out := tensor.New(tensor.F32, shape)
	dequantBF16Into(out.Storage().F32(), raw)
	return out
}

func dequantBF16Into(dst []float32, raw []byte) {
	for i := range dst {
		bits := binary.LittleEndian.Uint16(raw[2*i:])
		dst[i] = math.Float32frombits(uint32(bits) << 16)
	}
}
