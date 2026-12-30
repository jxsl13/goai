//go:build !purego

package vision

import "image"

var nativeResample = resampleKernels{gray4: gray4, horizontal: horizontal8, vertical: verticalRows16}

func verticalRows16(out, stage []byte, vertical []bicubicTap, rowBytes int, size image.Point) {
	resizeRows(size.Y, size.X, func(lo, hi int) {
		var gray []byte
		if rowBytes == size.X {
			gray = make([]byte, rowBytes)
		}
		for y := lo; y < hi; y++ {
			tap := vertical[y]
			row := out[y*3*size.X:][:3*size.X]
			dst := row
			if rowBytes == size.X {
				dst = gray
			}
			vertical16(&dst[0], &stage[tap.start*rowBytes], &tap.weights[0], rowBytes, len(tap.weights))
			if rowBytes == size.X {
				for i, v := range gray {
					row[3*i], row[3*i+1], row[3*i+2] = v, v, v
				}
			}
		}
	})
}

func horizontal8(out, in []byte, step int, taps []bicubicTap) {
	rgb8(&out[0], &in[0], &taps[0], len(taps), step)
}

//go:noescape
func rgb8(dst, src *byte, taps *bicubicTap, count, step int)

//go:noescape
func gray4(dst, src *byte, taps *bicubicTap, count, stride int)

//go:noescape
func vertical16(dst, src *byte, weights *int32, width, count int)
