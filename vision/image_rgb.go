package vision

import (
	"fmt"
	"image"
	"image/color"
	"math"

	"github.com/jxsl13/goai/internal/parallel"
)

// ResizeRGB returns tightly packed, row-major RGB bytes at size, using
// antialiased bicubic interpolation. It uses straight RGB and discards alpha.
// Source images with nonzero bounds origins are read from their top-left pixel.
func ResizeRGB(img image.Image, size image.Point) ([]byte, error) {
	return resizeRGB(img, size, bicubicFilter)
}

// resampleFilter is a separable Pillow resampling kernel: weight is defined on
// [-radius, radius] in output-pixel units.
type resampleFilter struct {
	radius float64
	weight func(u float64) float64
}

var (
	bicubicFilter = resampleFilter{2, func(u float64) float64 {
		switch {
		case u < 1:
			return ((1.5*u-2.5)*u)*u + 1
		case u < 2:
			return ((-.5*u+2.5)*u-4)*u + 2
		}
		return 0
	}}
	bilinearFilter = resampleFilter{1, func(u float64) float64 { return max(0, 1-u) }}
)

func resizeRGB(img image.Image, size image.Point, filter resampleFilter) ([]byte, error) {
	if img == nil {
		return nil, fmt.Errorf("vision: ResizeRGB needs an image")
	}
	bounds := img.Bounds()
	src := bounds.Size()
	if !validRGBSize(size) || !validRGBSize(src) || size.X > math.MaxInt/3/src.Y {
		return nil, fmt.Errorf("vision: invalid RGB resize from %v to %v", src, size)
	}
	var pix []uint8
	stride, channels := 3*src.X, 3
	if nrgba, ok := img.(*image.NRGBA); ok {
		pix = nrgba.Pix[nrgba.PixOffset(bounds.Min.X, bounds.Min.Y):]
		stride, channels = nrgba.Stride, 4
	} else {
		pix = packRGB(img, bounds)
	}
	if src == size && channels == 3 {
		return pix, nil
	}

	stage := make([]uint8, 3*size.X*src.Y)
	horizontal := resampleTaps(src.X, size.X, filter)
	resizeRows(src.Y, size.X, func(lo, hi int) {
		for y := lo; y < hi; y++ {
			in := pix[y*stride:][:src.X*channels]
			out := stage[y*size.X*3:][:size.X*3]
			if src.X == size.X {
				copyRGBRow(out, in, channels)
				continue
			}
			for x, tap := range horizontal {
				r, g, b := int32(1<<21), int32(1<<21), int32(1<<21)
				for j, w := range tap.weights {
					c := in[(tap.start+j)*channels:][:3]
					r += w * int32(c[0])
					g += w * int32(c[1])
					b += w * int32(c[2])
				}
				out[x*3], out[x*3+1], out[x*3+2] = bicubicByte(r), bicubicByte(g), bicubicByte(b)
			}
		}
	})
	if src.Y == size.Y {
		return stage, nil
	}

	out := make([]uint8, 3*size.X*size.Y)
	rowBytes := 3 * size.X
	vertical := resampleTaps(src.Y, size.Y, filter)
	resizeRows(size.Y, size.X, func(lo, hi int) {
		sums := make([]int32, rowBytes)
		for y := lo; y < hi; y++ {
			tap := vertical[y]
			for i := range sums {
				sums[i] = 1 << 21
			}
			for j, w := range tap.weights {
				row := stage[(tap.start+j)*rowBytes:][:rowBytes]
				for i, value := range row {
					sums[i] += w * int32(value)
				}
			}
			row := out[y*rowBytes:][:rowBytes]
			for i, v := range sums {
				row[i] = bicubicByte(v)
			}
		}
	})
	return out, nil
}

func validRGBSize(size image.Point) bool {
	return size.X > 0 && size.Y > 0 && size.X <= math.MaxInt/3/size.Y
}

func packRGB(img image.Image, b image.Rectangle) []uint8 {
	w, h := b.Dx(), b.Dy()
	out := make([]uint8, 3*w*h)
	// Standard JPEG images expose decoded luma and chroma without an interface
	// conversion. Each worker reads the source and writes disjoint rows.
	if src, ok := img.(*image.YCbCr); ok {
		resizeRows(h, w, func(lo, hi int) {
			for y := lo; y < hi; y++ {
				sy := b.Min.Y + y
				yi := src.YOffset(b.Min.X, sy)
				row := out[y*w*3:][:w*3]
				for x := range w {
					ci := src.COffset(b.Min.X+x, sy)
					row[x*3], row[x*3+1], row[x*3+2] = color.YCbCrToRGB(src.Y[yi+x], src.Cb[ci], src.Cr[ci])
				}
			}
		})
		return out
	}
	// image.Image does not require concurrent At calls.
	for y := range h {
		row := out[y*w*3:][:w*3]
		for x := range w {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			row[x*3], row[x*3+1], row[x*3+2] = c.R, c.G, c.B
		}
	}
	return out
}

func copyRGBRow(out, in []uint8, channels int) {
	if channels == 3 {
		copy(out, in)
		return
	}
	for i := 0; i < len(out)/3; i++ {
		src := in[i*4:][:3]
		dst := out[i*3:][:3]
		copy(dst, src)
	}
}

func resizeRows(h, w int, fn func(lo, hi int)) {
	if h*w < 32*1024 {
		fn(0, h)
		return
	}
	parallel.Rows(h, fn)
}

type bicubicTap struct {
	start   int
	weights []int32
}

// resampleTaps uses 22-bit fixed-point coefficients. Downsampling widens
// the kernel before normalizing the weights, providing antialiasing.
func resampleTaps(src, dst int, filter resampleFilter) []bicubicTap {
	if src == dst {
		return nil
	}
	ratio := float64(src) / float64(dst)
	support := max(1, ratio)
	taps := make([]bicubicTap, dst)
	scratch := make([]float64, 0, int(min(float64(src), 2*filter.radius*support+1)))
	var fixed []int32
	for i := range taps {
		center := (float64(i) + .5) * ratio
		start := int(max(0, center-filter.radius*support+.5))
		stop := int(min(float64(src), center+filter.radius*support+.5))
		weight := scratch[:stop-start]
		var total float64
		for j := range weight {
			v := filter.weight(math.Abs((float64(start+j) + .5 - center) / support))
			weight[j], total = v, total+v
		}
		begin := len(fixed)
		for _, w := range weight {
			fixed = append(fixed, int32(math.Round(w/total*(1<<22))))
		}
		taps[i] = bicubicTap{start: start, weights: fixed[begin:len(fixed):len(fixed)]}
	}
	return taps
}

func bicubicByte(sum int32) uint8 { return uint8(max(0, min(255, sum>>22))) }
