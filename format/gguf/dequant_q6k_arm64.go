//go:build arm64

package gguf

import "github.com/jxsl13/goai/internal/half"

// qKByteToF32Indexes starts with four byte-to-f32 expansion indexes. The
// trailing vectors describe the packed Q4_K scale/minimum shuffle: per-lane
// shifts, paired low-field indexes, and duplicated high-field indexes.
var qKByteToF32Indexes = [112]byte{
	16, 16, 16, 0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3,
	16, 16, 16, 4, 16, 16, 16, 5, 16, 16, 16, 6, 16, 16, 16, 7,
	16, 16, 16, 8, 16, 16, 16, 9, 16, 16, 16, 10, 16, 16, 16, 11,
	16, 16, 16, 12, 16, 16, 16, 13, 16, 16, 16, 14, 16, 16, 16, 15,
	0, 0xfc, 0, 0xfc, 0, 0xfc, 0, 0xfc, 0, 0xfc, 0, 0xfc, 0, 0xfc, 0, 0xfc,
	0, 4, 1, 5, 2, 6, 3, 7, 0, 4, 1, 5, 2, 6, 3, 7,
	8, 8, 9, 9, 10, 10, 11, 11, 8, 8, 9, 9, 10, 10, 11, 11,
}

// dequantQ6KBlocksNeon decodes complete Q6_K blocks into float32.
//
//go:noescape
func dequantQ6KBlocksNeon(dst *float32, raw *byte, f16 *float32, indexes *byte, blocks int)

func dequantQ6_KIntoArch(dst []float32, raw []byte) {
	if len(dst) == 0 {
		return
	}
	if len(dst)%qkK != 0 {
		panic("gguf: Q6_K output length must be a multiple of 256")
	}
	blocks := len(dst) / qkK
	_ = raw[blocks*q6kBlockSize-1]
	dequantQ6KBlocksNeon(&dst[0], &raw[0], half.F16TableBase(), &qKByteToF32Indexes[0], blocks)
}
