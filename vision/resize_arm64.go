//go:build !purego

package vision

var nativeResample = resampleKernels{gray4: gray4, horizontal: horizontal8, vertical: vertical16}

func horizontal8(out, in []byte, step int, taps []bicubicTap) {
	rgb8(&out[0], &in[0], &taps[0], len(taps), step)
}

//go:noescape
func rgb8(dst, src *byte, taps *bicubicTap, count, step int)

//go:noescape
func gray4(dst, src *byte, taps *bicubicTap, count, stride int)

//go:noescape
func vertical16(dst, src *byte, weights *int32, width, count int)

func packPrefix(out, in []byte, channels int) int {
	n := (len(out) / 3) &^ 15
	if n > 0 {
		_ = in[n*channels-1]
		pack16(&out[0], &in[0], n, channels)
	}
	return n
}

//go:noescape
func pack16(dst, src *byte, n, channels int)
