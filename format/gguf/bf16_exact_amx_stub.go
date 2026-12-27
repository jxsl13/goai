//go:build !darwin || !arm64

package gguf

func bf16DecodeExactAMX([]float32, []byte, []float32, int, int, int) bool {
	return false
}

func quantDecodeExactAMX([]float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}

func quantDecodeShort(QuantType, []float32, []float32, int, int, int, func([]float32, int)) bool {
	return false
}
