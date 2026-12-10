package half

import "unsafe"

//go:noescape
func widenBF16Blocks(dst *float32, src *byte, blocks int)

func widenBF16Prefix[T byte | uint16](dst []float32, src []T) int {
	blocks := len(dst) / 16
	if blocks > 0 {
		widenBF16Blocks(&dst[0], (*byte)(unsafe.Pointer(&src[0])), blocks)
	}
	return blocks * 16
}
