//go:build !purego

package audio

//go:noescape
func pcm16Rows(out *float32, src *byte, blocks, channels int, scale float32)

func pcm16Blocks(out []float32, src []byte, channels int) int {
	n := len(out) &^ 7
	if n > 0 {
		pcm16Rows(&out[0], &src[0], n/8, channels, 1/float32(32768*channels))
	}
	return n
}
