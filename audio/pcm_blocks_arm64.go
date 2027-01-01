//go:build !purego && !race

package audio

//go:noescape
func pcm8Rows(out *float32, src *byte, blocks, channels int)

//go:noescape
func pcm24Rows(out *float32, src *byte, blocks, channels int)

//go:noescape
func pcm32Rows(out *float32, src *byte, blocks, channels, kind int)

func pcmBlocks(out []float32, src []byte, kind uint16, bits, channels int) int {
	block := 16 / channels
	if bits == 32 {
		block = 8 / channels
	}
	groups := len(out) / block
	if groups == 0 {
		return 0
	}
	switch bits {
	case 8:
		pcm8Rows(&out[0], &src[0], groups, channels)
	case 24:
		pcm24Rows(&out[0], &src[0], groups, channels)
	case 32:
		pcm32Rows(&out[0], &src[0], groups, channels, int(kind))
	}
	return groups * block
}

//go:noescape
func pcm24Six(out *float32, src *byte, pairs int, denom float64)

func pcmSixBlocks(out []float32, src []byte) int {
	n := len(out) &^ 1
	if n > 0 {
		pcm24Six(&out[0], &src[0], n/2, 6<<23)
	}
	return n
}
