package simd

//go:noescape
func widenBF16Blocks(dst *float32, src *byte, blocks int)

func widenBF16Prefix(dst []float32, src []byte) int {
	blocks := len(dst) / 16
	if blocks > 0 {
		widenBF16Blocks(&dst[0], &src[0], blocks)
	}
	return blocks * 16
}
