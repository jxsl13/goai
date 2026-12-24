package gguf

import (
	"encoding/binary"
	"fmt"

	"github.com/jxsl13/goai/tensor"
)

// maxExactF32 bounds the integers that every float32 near them can represent.
const maxExactF32 = 1 << 24

// decodeI32 converts an integer table to F32, the type of all decoded tensors.
// It fails instead of rounding a value that F32 cannot hold.
func decodeI32(shape tensor.Shape, raw []byte) (*tensor.Tensor, error) {
	t := tensor.New(tensor.F32, shape)
	dst := t.Storage().F32()
	for i := range dst {
		v := int32(binary.LittleEndian.Uint32(raw[4*i:]))
		if v < -maxExactF32 || v > maxExactF32 {
			return nil, fmt.Errorf("gguf: I32 value %d at element %d is not exact in F32", v, i)
		}
		dst[i] = float32(v)
	}
	return t, nil
}

// encodeI32 stores the integers of t. It fails on any other value.
func encodeI32(t *tensor.Tensor) ([]byte, error) {
	size, err := byteSize(tI32, t.Numel())
	if err != nil {
		return nil, err
	}
	t = t.Cast(tensor.F64).Contiguous()
	out := make([]byte, size)
	for i, v := range t.Storage().F64()[t.Offset():][:t.Numel()] {
		if !(v >= -maxExactF32 && v <= maxExactF32) || v != float64(int32(v)) {
			return nil, fmt.Errorf("gguf: element %d is %v, I32 needs an integer of at most 24 bits", i, v)
		}
		binary.LittleEndian.PutUint32(out[4*i:], uint32(int32(v)))
	}
	return out, nil
}
