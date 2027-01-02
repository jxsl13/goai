package vision

import (
	"encoding/binary"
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

type horizontalFilter func(out, in []byte, step int, taps []bicubicTap)

// A nil kernel selects scalar filtering for that axis.
type resampleKernels struct {
	gray4      func(dst, src *byte, taps *bicubicTap, count, stride int)
	horizontal horizontalFilter
	prepare    func([]bicubicTap, int) horizontalFilter
	vertical   func(dst, src *byte, weights *int32, width, count int)
}

func resizeRGB(img image.Image, size image.Point, filter resampleFilter) ([]byte, error) {
	return resizeWithKernels(img, size, filter, nativeResample)
}

func resizeWithKernels(img image.Image, size image.Point, filter resampleFilter, kernels resampleKernels) ([]byte, error) {
	return (*RGBResizer)(nil).resize(nil, img, size, filter, kernels)
}

func (r *RGBResizer) resize(dst []byte, img image.Image, size image.Point, filter resampleFilter, kernels resampleKernels) ([]byte, error) {
	if img == nil {
		return nil, fmt.Errorf("vision: ResizeRGB needs an image")
	}
	bounds := img.Bounds()
	src := bounds.Size()
	if !validRGBSize(size) || !validRGBSize(src) || size.X > math.MaxInt/3/src.Y {
		return nil, fmt.Errorf("vision: invalid RGB resize from %v to %v", src, size)
	}
	var pix []uint8
	var jpeg *image.YCbCr
	var rgba *image.RGBA
	stride, channels := 3*src.X, 3
	switch im := img.(type) {
	case *image.NRGBA:
		pix, stride, channels = im.Pix, im.Stride, 4
	case *image.RGBA:
		rgba = im
		pix, stride, channels = im.Pix, im.Stride, 4
	case *image.YCbCr:
		jpeg = im
	case *image.Gray:
		pix, stride, channels = im.Pix, im.Stride, 1
	default:
		if src == size {
			return packRGB(dst, img, bounds), nil
		}
		if r != nil {
			r.packed = packRGB(r.packed, img, bounds)
			pix = r.packed
		} else {
			pix = packRGB(nil, img, bounds)
		}
	}

	// Gray channels have identical filtered values. Expand only at output.
	rowBytes := 3 * size.X
	if channels == 1 {
		rowBytes = size.X
	}
	plan := r.filters(src, size, channels == 1, filter, kernels)
	out := resizeBuffer(dst, 3*size.X*size.Y)
	stage := out
	if src.Y != size.Y || channels == 1 && src.X != size.X {
		if r != nil {
			r.stage = resizeBuffer(r.stage, rowBytes*src.Y)
			stage = r.stage
		} else {
			stage = make([]byte, rowBytes*src.Y)
		}
	}
	var job *resizeJob
	if r == nil {
		job = &resizeJob{}
	} else {
		if r.job == nil {
			r.job = &resizeJob{}
		}
		job = r.job
		// Only the worker callback survives across calls.
		defer func() { *job = resizeJob{dispatch: job.dispatch} }()
	}
	*job = resizeJob{
		plan: plan, kernels: kernels, dispatch: job.dispatch,
		pix: pix, jpeg: jpeg, rgba: rgba,
		stride: stride, channels: channels, rowBytes: rowBytes, stage: stage, out: out,
	}
	job.run(r, src.Y, false)
	if src.Y != size.Y {
		job.run(r, size.Y, true)
	} else if channels == 1 && src.X != size.X {
		expandGray(out, stage)
	}
	return out, nil
}

func (j *resizeJob) horizontal(lo, hi int, tmp *resizeScratch) {
	src, size, plan := j.plan.src, j.plan.size, &j.plan
	horizontal := plan.horizontal
	jpeg, rgba := j.jpeg, j.rgba
	stage, rowBytes := j.stage, j.rowBytes
	pix, stride, channels := j.pix, j.stride, j.channels
	if channels == 1 && src == size {
		for y := lo; y < hi; y++ {
			expandGray(stage[y*3*rowBytes:][:3*rowBytes], pix[y*stride:][:src.X])
		}
		return
	}
	// Reuse one decoded source row per worker. Opaque RGBA rows can
	// be read in place, just like NRGBA.
	var scratch []byte
	if jpeg != nil && src.X != size.X {
		scratch = tmp.bytes(3 * src.X)
	}
	if plan.vector && channels == 1 && j.kernels.gray4 != nil {
		for ; lo+4 <= hi; lo += 4 {
			j.kernels.gray4(&stage[lo*rowBytes], &pix[lo*stride], &horizontal[0], size.X, stride)
		}
	}
	for y := lo; y < hi; y++ {
		out := stage[y*rowBytes:][:rowBytes]
		var in []byte
		step := channels
		if jpeg != nil {
			if src.X == size.X {
				ycbcrRow(jpeg, jpeg.Rect.Min.Y+y, out, nil, nil, nil)
				continue
			}
			ycbcrRow(jpeg, jpeg.Rect.Min.Y+y, scratch, nil, nil, nil)
			in = scratch
		} else {
			in = pix[y*stride:][:src.X*channels]
			if rgba != nil && !opaqueRow(in) {
				if src.X == size.X {
					straightRGBRow(out, in)
					continue
				}
				if scratch == nil {
					scratch = tmp.bytes(3 * src.X)
				}
				straightRGBRow(scratch, in)
				in, step = scratch, 3
			}
		}
		if plan.vector && step != 1 {
			plan.filterRow(out, in, step, horizontal)
		} else {
			filterRGBRow(out, in, step, horizontal)
		}
	}
}

func (j *resizeJob) vertical(lo, hi int, tmp *resizeScratch) {
	size, vertical := j.plan.size, j.plan.vertical
	rowBytes, channels := j.rowBytes, j.channels
	out, stage := j.out, j.stage
	if j.kernels.vertical != nil && rowBytes >= 16 {
		var gray []byte
		if channels == 1 {
			gray = tmp.bytes(rowBytes)
		}
		for y := lo; y < hi; y++ {
			tap := vertical[y]
			row := out[y*3*size.X:][:3*size.X]
			target := row
			if channels == 1 {
				target = gray
			}
			j.kernels.vertical(&target[0], &stage[tap.start*rowBytes], &tap.weights[0], rowBytes, len(tap.weights))
			if channels == 1 {
				expandGray(row, gray)
			}
		}
		return
	}
	sums := tmp.accum(rowBytes)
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
		row := out[y*3*size.X:][:3*size.X]
		if channels == 1 {
			for i, v := range sums {
				c := bicubicByte(v)
				row[3*i], row[3*i+1], row[3*i+2] = c, c, c
			}
			continue
		}
		for i, v := range sums {
			row[i] = bicubicByte(v)
		}
	}
}

func filterRGBRow(out, in []byte, step int, taps []bicubicTap) {
	if taps == nil {
		if step == 1 {
			copy(out, in)
		} else {
			copyRGBRow(out, in, step)
		}
		return
	}
	if step == 1 {
		for x, tap := range taps {
			sum := int32(1 << 21)
			weights := tap.weights
			row := in[tap.start:]
			for len(weights) >= 4 {
				w, p := (*[4]int32)(weights), (*[4]byte)(row)
				sum += w[0]*int32(p[0]) + w[1]*int32(p[1]) + w[2]*int32(p[2]) + w[3]*int32(p[3])
				weights, row = weights[4:], row[4:]
			}
			for j, w := range weights {
				sum += w * int32(row[j])
			}
			out[x] = bicubicByte(sum)
		}
		return
	}
	for x, tap := range taps {
		r, g, b := int32(1<<21), int32(1<<21), int32(1<<21)
		row := in[tap.start*step:]
		// Fixed pixel offsets let the compiler check one group at a time.
		weights := tap.weights
		if step == 4 {
			for len(weights) >= 4 {
				w := (*[4]int32)(weights)
				p := (*[16]byte)(row)
				r += w[0]*int32(p[0]) + w[1]*int32(p[4]) + w[2]*int32(p[8]) + w[3]*int32(p[12])
				g += w[0]*int32(p[1]) + w[1]*int32(p[5]) + w[2]*int32(p[9]) + w[3]*int32(p[13])
				b += w[0]*int32(p[2]) + w[1]*int32(p[6]) + w[2]*int32(p[10]) + w[3]*int32(p[14])
				weights = weights[4:]
				row = row[16:]
			}
		} else {
			for len(weights) >= 4 {
				w := (*[4]int32)(weights)
				p := (*[12]byte)(row)
				r += w[0]*int32(p[0]) + w[1]*int32(p[3]) + w[2]*int32(p[6]) + w[3]*int32(p[9])
				g += w[0]*int32(p[1]) + w[1]*int32(p[4]) + w[2]*int32(p[7]) + w[3]*int32(p[10])
				b += w[0]*int32(p[2]) + w[1]*int32(p[5]) + w[2]*int32(p[8]) + w[3]*int32(p[11])
				weights = weights[4:]
				row = row[12:]
			}
		}
		for _, w := range weights {
			r += w * int32(row[0])
			g += w * int32(row[1])
			b += w * int32(row[2])
			row = row[step:]
		}
		out[3*x], out[3*x+1], out[3*x+2] = bicubicByte(r), bicubicByte(g), bicubicByte(b)
	}
}

func validRGBSize(size image.Point) bool {
	return size.X > 0 && size.Y > 0 && size.X <= math.MaxInt/3/size.Y
}

func packRGB(dst []byte, img image.Image, b image.Rectangle) []uint8 {
	w, h := b.Dx(), b.Dy()
	out := resizeBuffer(dst, 3*w*h)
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

func opaqueRow(pix []byte) bool {
	const mask = 0xff000000ff000000
	for len(pix) >= 8 {
		if binary.LittleEndian.Uint64(pix)&mask != mask {
			return false
		}
		pix = pix[8:]
	}
	for i := 3; i < len(pix); i += 4 {
		if pix[i] != 255 {
			return false
		}
	}
	return true
}

// Cancel the common factor 257 in color.NRGBAModel's 16-bit division.
func straightRGBRow(row, in []byte) {
	for x := 0; x < len(row)/3; x++ {
		p, dst := in[4*x:][:4], row[3*x:][:3]
		switch a := uint32(p[3]); a {
		case 255:
			copy(dst, p)
		case 0:
			clear(dst)
		default:
			for j := range dst {
				dst[j] = byte((uint32(p[j]) * 65535 / a) >> 8)
			}
		}
	}
}

func expandGray(out, in []byte) {
	for i := packPrefix(out, in, 1); i < len(in); i++ {
		v := in[i]
		out[3*i], out[3*i+1], out[3*i+2] = v, v, v
	}
}

func copyRGBRow(out, in []uint8, channels int) {
	if channels == 3 {
		copy(out, in)
		return
	}
	for i := packPrefix(out, in, 4); i < len(out)/3; i++ {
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
func resampleTaps(src, dst int, filter resampleFilter, align int) []bicubicTap {
	if src == dst {
		return nil
	}
	ratio := float64(src) / float64(dst)
	support := max(1, ratio)
	taps := make([]bicubicTap, dst)
	scratch := make([]float64, 0, int(min(float64(src), 2*filter.radius*support+1)))
	fixed := make([]int32, 0, len(taps)*((cap(scratch)+align-1)/align*align))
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
		// Zero coefficients may cover extra pixels within this same row.
		// Shift the final window back so no load crosses the right edge.
		width := (len(weight) + align - 1) / align * align
		first := min(start, src-width)
		begin := len(fixed)
		fixed = fixed[:begin+width]
		for j, w := range weight {
			fixed[begin+start-first+j] = int32(math.Round(w / total * (1 << 22)))
		}
		taps[i] = bicubicTap{start: first, weights: fixed[begin:len(fixed):len(fixed)]}
	}
	return taps
}

func bicubicByte(sum int32) uint8 { return uint8(max(0, min(255, sum>>22))) }

// ycbcrRow emits either interleaved RGB bytes or planar float32 samples.
// Chroma covers one, two or four luma samples horizontally. COffset
// supplies the correct vertical offset even for subsampled crops.
func ycbcrRow(src *image.YCbCr, y int, rgb []byte, r, g, b []float32) {
	x0 := src.Rect.Min.X
	yi := src.YOffset(x0, y)
	row := src.Y[yi:][:src.Rect.Dx()]
	step := 1
	switch src.SubsampleRatio {
	case image.YCbCrSubsampleRatio420, image.YCbCrSubsampleRatio422:
		step = 2
	case image.YCbCrSubsampleRatio410, image.YCbCrSubsampleRatio411:
		step = 4
	}
	// Integer division truncates toward zero for negative origins.
	// Peel the irregular prefix using the original coordinates.
	x := 0
	if step > 1 {
		for x < len(row) && (x0+x < 0 || (x0+x)&(step-1) != 0) {
			j := src.COffset(x0+x, y)
			red, green, blue := color.YCbCrToRGB(row[x], src.Cb[j], src.Cr[j])
			if rgb != nil {
				rgb[x*3], rgb[x*3+1], rgb[x*3+2] = red, green, blue
			} else {
				r[x], g[x], b[x] = imageUnit[red], imageUnit[green], imageUnit[blue]
			}
			x++
		}
	}
	if x == len(row) {
		return
	}
	ci := src.COffset(x0+x, y)
	n := chromaPrefix(row[x:], src.Cb[ci:], src.Cr[ci:], step, x, rgb, r, g, b)
	x += n
	ci += n / step
	if step == 2 {
		for ; x+1 < len(row); x += 2 {
			u, v := int32(src.Cb[ci])-128, int32(src.Cr[ci])-128
			ci++
			dr, dg, db := 91881*v, -22554*u-46802*v, 116130*u
			r0, g0, b0 := jpegRGB(row[x], dr, dg, db)
			r1, g1, b1 := jpegRGB(row[x+1], dr, dg, db)
			if rgb != nil {
				p := rgb[x*3:][:6]
				p[0], p[1], p[2], p[3], p[4], p[5] = r0, g0, b0, r1, g1, b1
			} else {
				r[x], g[x], b[x] = imageUnit[r0], imageUnit[g0], imageUnit[b0]
				r[x+1], g[x+1], b[x+1] = imageUnit[r1], imageUnit[g1], imageUnit[b1]
			}
		}
	}

	for ; x < len(row); x++ {
		u, v := int32(src.Cb[ci])-128, int32(src.Cr[ci])-128
		red, green, blue := jpegRGB(row[x], 91881*v, -22554*u-46802*v, 116130*u)
		if rgb != nil {
			rgb[x*3], rgb[x*3+1], rgb[x*3+2] = red, green, blue
		} else {
			r[x], g[x], b[x] = imageUnit[red], imageUnit[green], imageUnit[blue]
		}
		if (x0+x)&(step-1) == step-1 {
			ci++
		}
	}
}

func jpegRGB(y byte, dr, dg, db int32) (byte, byte, byte) {
	yy := int32(y) * 0x10101
	return jpegChannel(yy + dr), jpegChannel(yy + dg), jpegChannel(yy + db)
}

// The high half is a signed value in [-227, 480]. Clear negative
// values, then set all low bits when the positive value exceeds 255.
func jpegChannel(v int32) byte {
	v >>= 16
	v &^= v >> 31
	return byte(v | ((255 - v) >> 31))
}
