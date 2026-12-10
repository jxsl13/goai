package half

import "unsafe"

//go:noescape
func widenF16Blocks(dst *float32, src unsafe.Pointer, blocks int)

func widenF16Prefix[T byte | uint16](dst []float32, src []T) int {
	blocks := len(dst) / 8
	if blocks != 0 {
		widenF16Blocks(&dst[0], unsafe.Pointer(&src[0]), blocks)
	}
	return blocks * 8
}
