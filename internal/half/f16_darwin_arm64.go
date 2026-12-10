package half

//go:noescape
func widenF16Blocks(dst *float32, src *uint16, blocks int)

func widenF16Prefix(dst []float32, src []uint16) int {
	blocks := len(src) / 8
	if blocks != 0 {
		widenF16Blocks(&dst[0], &src[0], blocks)
	}
	return blocks * 8
}
