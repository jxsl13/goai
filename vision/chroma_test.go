package vision

import (
	"image"
	"image/color"
	"testing"
)

// When adjacent pixels share chroma, give each a different luma.
// Each horizontal layout covers all 256³ triples exactly once.
func TestYCbCrEveryTriple(t *testing.T) {
	for i, ratio := range []image.YCbCrSubsampleRatio{image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio411} {
		step := 1 << i
		n := (1 << 16) * step
		src := image.NewYCbCr(image.Rect(0, 0, n, 1), ratio)
		for j := range src.Cb {
			src.Cb[j], src.Cr[j] = byte(j>>8), byte(j)
		}
		rgb := make([]byte, n*3)
		r, g, b := make([]float32, n), make([]float32, n), make([]float32, n)
		for y := 0; y < 256; y += step {
			for j := range src.Y {
				src.Y[j] = byte(y + j%step)
			}
			ycbcrRow(src, 0, rgb, nil, nil, nil)
			ycbcrRow(src, 0, nil, r, g, b)
			for j, luma := range src.Y {
				cb, cr := src.Cb[j/step], src.Cr[j/step]
				red, green, blue := color.YCbCrToRGB(luma, cb, cr)
				if rgb[3*j] != red || rgb[3*j+1] != green || rgb[3*j+2] != blue ||
					r[j] != float32(red)/255 || g[j] != float32(green)/255 || b[j] != float32(blue)/255 {
					t.Fatalf("%v Y=%d Cb=%d Cr=%d mismatch", ratio, luma, cb, cr)
				}
			}
		}
	}
}
