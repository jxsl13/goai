//go:build !arm64

package gguf

func dequantIQ4_NLInto(dst []float32, raw []byte) {
	dequantIQ4NLScalarInto(dst, raw)
}
