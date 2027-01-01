package half

//go:noescape
func narrowBF16Blocks(dst *uint16, src *float32, count int)

func narrowBF16Prefix(dst []uint16, src []float32) int {
	n := len(src) &^ 15
	if n != 0 && !tryNativeBF16(&dst[0], &src[0], n) {
		narrowBF16Blocks(&dst[0], &src[0], n)
	}
	return n
}
