package half

//go:noescape
func narrowF16Blocks(dst *uint16, src *float32, count int) (done int)

//go:noescape
func narrowBF16Blocks(dst *uint16, src *float32, count int)

func narrowF16Prefix(dst []uint16, src []float32) int {
	if n := len(src) &^ 15; n != 0 {
		return narrowF16Blocks(&dst[0], &src[0], n)
	}
	return 0
}

func narrowBF16Prefix(dst []uint16, src []float32) int {
	n := len(src) &^ 15
	if n != 0 {
		narrowBF16Blocks(&dst[0], &src[0], n)
	}
	return n
}
