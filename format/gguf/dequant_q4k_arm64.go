//go:build arm64

package gguf

import "github.com/jxsl13/goai/internal/half"

// dequantQ4KBlocksNeon decodes a run of complete Q4_K blocks into float32.
//
//go:noescape
func dequantQ4KBlocksNeon(dst *float32, raw *byte, f16 *float32, indexes *byte, blocks int)

func dequantQ4_KIntoArch(dst []float32, raw []byte) {
	if len(dst) == 0 {
		return
	}
	if len(dst)%qkK != 0 {
		panic("gguf: Q4_K output length must be a multiple of 256")
	}
	blocks := len(dst) / qkK
	_ = raw[blocks*q4kBlockSize-1]
	dequantQ4KBlocksNeon(&dst[0], &raw[0], half.F16TableBase(), &qKByteToF32Indexes[0], blocks)
}
