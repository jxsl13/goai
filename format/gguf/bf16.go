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

func dotBF16Row(input []float32, weights []byte) float64 {
	var sum float64
	for j, x := range input {
		//perfscan:ignore PS4001 widening and accumulation share this pass over the BF16 bytes
		bits := binary.LittleEndian.Uint16(weights[j*2:])
		w := math.Float32frombits(uint32(bits) << 16)
		sum += float64(x) * float64(w)
	}
	return sum
}

func dotBF16Pair(first, second []float32, weights []byte) (float64, float64) {
	var a, b float64
	for j, x := range first {
		//perfscan:ignore PS4001 widening and accumulation share this pass over the BF16 bytes
		bits := binary.LittleEndian.Uint16(weights[j*2:])
		w := float64(math.Float32frombits(uint32(bits) << 16))
		a += float64(x) * w
		b += float64(second[j]) * w
	}
	return a, b
}

func dotBF16Four(first, second, third, fourth []float32, weights []byte) (float64, float64, float64, float64) {
	var a, b, c, d float64
	for j, x := range first {
		//perfscan:ignore PS4001 widening and accumulation share this pass over the BF16 bytes
		bits := binary.LittleEndian.Uint16(weights[j*2:])
		w := float64(math.Float32frombits(uint32(bits) << 16))
		a += float64(x) * w
		b += float64(second[j]) * w
		c += float64(third[j]) * w
		d += float64(fourth[j]) * w
	}
	return a, b, c, d
}
