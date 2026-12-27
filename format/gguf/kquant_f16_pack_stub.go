//go:build !darwin || !arm64 || !cgo

package gguf

import "github.com/jxsl13/goai/tensor"

func quantDecodeAMXHalf([]float32, []byte, []float32, QuantType, int, int, int, int) bool {
	return false
}

func quantDecodeAMXHalfGroup(*tensor.Tensor, []QuantTensor) ([3]*tensor.Tensor, bool) {
	return [3]*tensor.Tensor{}, false
}

func quantDecodeAMXHalfGroupInto([][]float32, *tensor.Tensor, []QuantTensor) bool { return false }
