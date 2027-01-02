package vision

import (
	"fmt"
	"image"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// FitImageSize rounds src to positive multiples of multiple while fitting
// the inclusive pixel bounds. It uses nearest rounding with ties to even,
// then scales proportionally when the rounded size is outside the budget.
// A zero minPixels sets no lower budget. An error means this rounding policy
// could not produce a valid size.
func FitImageSize(src image.Point, multiple, minPixels, maxPixels int) (image.Point, error) {
	if !validRGBSize(src) || multiple < 1 || minPixels < 0 || maxPixels < max(1, minPixels) || multiple > maxPixels/multiple {
		return image.Point{}, fmt.Errorf("vision: invalid size %v, multiple %d or pixel budget [%d,%d]", src, multiple, minPixels, maxPixels)
	}
	t := float64(multiple)
	w, h := roundImageSize(float64(src.X), float64(src.Y), t, minPixels, maxPixels)
	w, h = max(w, t), max(h, t)
	if max(w, h) >= float64(math.MaxInt) {
		return image.Point{}, fmt.Errorf("vision: fitted dimensions exceed addressable size")
	}
	size := image.Pt(int(w), int(h))
	if !validRGBSize(size) || size.X > maxPixels/size.Y || size.X*size.Y < minPixels {
		return image.Point{}, fmt.Errorf("vision: size %v fitted to %v outside pixel budget [%d,%d]", src, size, minPixels, maxPixels)
	}
	return size, nil
}

// roundImageSize shares the Qwen and PaddleOCR rounding math. Each model
// applies its own policy for dimensions smaller than one patch group.
func roundImageSize(w, h, tile float64, minPixels, maxPixels int) (float64, float64) {
	rw, rh := math.RoundToEven(w/tile)*tile, math.RoundToEven(h/tile)*tile
	switch pixels := rw * rh; {
	case pixels > float64(maxPixels):
		ratio := math.Sqrt(w * h / float64(maxPixels))
		rw, rh = math.Floor(w/ratio/tile)*tile, math.Floor(h/ratio/tile)*tile
	case pixels < float64(minPixels):
		ratio := math.Sqrt(float64(minPixels) / (w * h))
		rw, rh = math.Ceil(w*ratio/tile)*tile, math.Ceil(h*ratio/tile)*tile
	}
	return rw, rh
}

// Keep division rounding identical to float32(v)/255.
var imageUnit = func() [256]float32 {
	var values [256]float32
	for i := range values {
		values[i] = float32(i) / 255
	}
	return values
}()

// ImageTensor converts a Go image to a CPU tensor [1,3,H,W] of float32
// RGB values in [0,1]. It uses the high bytes of color.Color.RGBA, so
// translucent pixels are alpha-premultiplied and the alpha channel is dropped.
func ImageTensor(img image.Image) (*tensor.Tensor, error) {
	return ImageTensorInto(nil, img)
}

// ImageTensorInto converts img as in [ImageTensor], using the beginning
// of dst when its capacity holds three full image planes. Otherwise it
// allocates fresh storage. The returned tensor aliases the chosen storage.
// Keep dst disjoint from the image and consume or copy the tensor before
// reusing the destination. Validation errors leave dst unchanged.
func ImageTensorInto(dst []float32, img image.Image) (*tensor.Tensor, error) {
	if img == nil {
		return nil, fmt.Errorf("vision: ImageTensor needs an image")
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 || w > math.MaxInt/12/h {
		return nil, fmt.Errorf("vision: invalid image bounds %v", b)
	}
	plane := w * h
	if cap(dst) < 3*plane {
		dst = make([]float32, 3*plane)
	}
	data := dst[: 3*plane : 3*plane]
	// Only standard in-memory images guarantee independent pixel reads.
	fill := func(lo, hi int) {
		for y := lo; y < hi; y++ {
			start := y * w
			r, g, blue := data[start:][:w], data[plane+start:][:w], data[2*plane+start:][:w]
			switch src := img.(type) {
			case *image.RGBA:
				row := src.Pix[y*src.Stride:][:4*w]
				for x := rgbaPlanes(row, r, g, blue); x < w; x++ {
					p := row[4*x:][:3]
					r[x], g[x], blue[x] = imageUnit[p[0]], imageUnit[p[1]], imageUnit[p[2]]
				}
			case *image.NRGBA:
				row := src.Pix[y*src.Stride:][:4*w]
				for x := nrgbaPlanes(row, r, g, blue); x < w; x++ {
					p := row[4*x:][:4]
					// Match color.NRGBA.RGBA's 16-bit premultiplication before truncating.
					a := uint32(p[3]) * 257
					r[x] = imageUnit[uint32(p[0])*a/255>>8]
					g[x] = imageUnit[uint32(p[1])*a/255>>8]
					blue[x] = imageUnit[uint32(p[2])*a/255>>8]
				}
			case *image.Gray:
				row := src.Pix[y*src.Stride:][:w]
				start := grayPlanes(row, r, g, blue)
				for x := start; x < w; x++ {
					r[x] = imageUnit[row[x]]
				}
				copy(g[start:], r[start:])
				copy(blue[start:], r[start:])
			case *image.YCbCr:
				ycbcrRow(src, b.Min.Y+y, nil, r, g, blue)
			default:
				for x := range w {
					rr, gg, bb, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
					r[x], g[x], blue[x] = float32(rr>>8)/255, float32(gg>>8)/255, float32(bb>>8)/255
				}
			}
		}
	}
	switch img.(type) {
	case *image.RGBA, *image.NRGBA, *image.Gray, *image.YCbCr:
		resizeRows(h, w, fill)
	default:
		fill(0, h)
	}
	return tensor.WrapFloat32(tensor.Shape{1, 3, h, w}, data), nil
}

// ResizeImage resizes the spatial axes of an F32 or F64 NCHW tensor on ctx
// using nearest-neighbor or half-pixel bilinear interpolation.
func ResizeImage(ctx *backend.Context, x *tensor.Tensor, size image.Point, mode backend.UpsampleMode) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 4 || min(size.X, size.Y) <= 0 {
		return nil, fmt.Errorf("vision: ResizeImage needs an NCHW tensor and a positive size")
	}
	return imageOp(ctx, backend.OpUpsample2D, backend.UpsampleAttrs{OutH: size.Y, OutW: size.X, Mode: mode}, x)
}

// NormalizeImage returns a normalized copy of an F32 or F64 NCHW tensor.
// mean and std contain one finite value per channel, and std must be positive.
// Pixel values are assumed to be in the units expected by mean and std.
func NormalizeImage(x *tensor.Tensor, mean, std []float64) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 4 || (x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64) {
		return nil, fmt.Errorf("vision: NormalizeImage needs an F32 or F64 NCHW tensor")
	}
	s := x.Shape()
	if len(mean) != s[1] || len(std) != s[1] {
		return nil, fmt.Errorf("vision: normalization needs %d means and standard deviations", s[1])
	}
	for i, m := range mean {
		d := std[i]
		if !(d > 0) || math.IsInf(d, 0) || math.IsNaN(m) || math.IsInf(m, 0) ||
			x.Dtype() == tensor.F32 && (math.Abs(m) > math.MaxFloat32 || d > math.MaxFloat32 || float32(d) == 0) {
			return nil, fmt.Errorf("vision: invalid normalization statistics at channel %d", i)
		}
	}
	out := tensor.NewOn(x.Device(), x.Dtype(), s)
	if out.Numel() == 0 {
		return out, nil
	}
	switch x.Dtype() {
	case tensor.F32:
		normalizeImagePlanes(out.Storage().F32(), x.Storage().F32(), x, mean, std, normalize32, transpose32)
	case tensor.F64:
		normalizeImagePlanes(out.Storage().F64(), x.Storage().F64(), x, mean, std, normalize64, transpose64)
	}
	return out, nil
}

// Read each view directly. Splitting rows also parallelizes a single plane.
func normalizeImagePlanes[T float32 | float64](dst, src []T, x *tensor.Tensor, mean, std []float64, unit func([]T, []T, T, T), transpose func(*T, *T, int, int, T, T)) {
	s, st := x.Shape(), x.Strides()
	channels, h, w := s[1], s[2], s[3]
	offset := x.Offset()
	resizeRows(s[0]*channels*h, w, func(lo, hi int) {
		for lo < hi {
			p, y := lo/h, lo%h
			c := p % channels
			m, d := T(mean[c]), T(std[c])
			rows := min(h-y, hi-lo)
			base := offset + (p/channels)*st[0] + c*st[1] + y*st[2]
			out := dst[lo*w:][:rows*w]
			switch {
			case st[3] == 1 && st[2] == w:
				unit(out, src[base:][:len(out)], m, d)
			case st[3] == 1:
				for row := range rows {
					unit(out[row*w:][:w], src[base+row*st[2]:][:w], m, d)
				}
			default:
				normalizeStrided(out, src, base, rows, w, st[2], st[3], m, d, transpose)
			}
			lo += rows
		}
	})
}

// Keep adjacent rows in cache. When the source is contiguous along
// height, load four adjacent values per column and transpose in registers.
func normalizeStrided[T float32 | float64](out, src []T, base, rows, w, sy, sx int, m, d T, transpose func(*T, *T, int, int, T, T)) {
	first := 0
	// Bound the entire read before passing raw pointers to the kernel.
	if transpose != nil && sy == 1 && w%4 == 0 && sx > 0 && base >= 0 && base <= len(src)-rows && sx <= (len(src)-base-rows)/(w-1) {
		for ; first+4 <= rows; first += 4 {
			transpose(&out[first*w], &src[base+first], w, sx, m, d)
		}
	}
	for block := first; block < rows; block += 16 {
		for col := 0; col < w; col += 32 {
			for row := block; row < min(rows, block+16); row++ {
				start := base + row*sy
				dst := out[row*w+col : row*w+min(w, col+32)]
				pos := start + col*sx
				for j := range dst {
					dst[j] = normalizeImageValue(src[pos], m, d)
					pos += sx
				}
			}
		}
	}
}

func normalizeScalar[T float32 | float64](dst, src []T, m, d T) {
	for i, v := range src {
		dst[i] = normalizeImageValue(v, m, d)
	}
}

func normalizeImageValue[T float32 | float64](v, mean, std T) T { return (v - mean) / std }

// ReflectPadImage pads the spatial axes of an NCHW image tensor on ctx,
// reflecting pixels without repeating the edge pixel.
func ReflectPadImage(ctx *backend.Context, x *tensor.Tensor, pad backend.ReflectPad2DAttrs) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 4 {
		return nil, fmt.Errorf("vision: ReflectPadImage needs an NCHW tensor")
	}
	return imageOp(ctx, backend.OpReflectPad2D, pad, x)
}

// CropImage returns an NCHW view of the half-open rectangle r in zero-based
// image coordinates. The result shares storage with x.
func CropImage(x *tensor.Tensor, r image.Rectangle) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 4 {
		return nil, fmt.Errorf("vision: CropImage needs an NCHW tensor")
	}
	rows, err := x.Slice(2, r.Min.Y, r.Max.Y)
	if err != nil {
		return nil, err
	}
	return rows.Slice(3, r.Min.X, r.Max.X)
}

func imageOp(ctx *backend.Context, op backend.Op, attrs backend.Attrs, x *tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, op, []*tensor.Tensor{x}, attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

// symmetricIndices mirrors the boundary including its outer pixel, as in the
// dataset's symmetric padding to the model's spatial multiple.
func symmetricIndices(size, padded int) []int {
	indices := make([]int, padded)
	for i := range indices {
		x := i % (2 * size)
		if x >= size {
			x = 2*size - 1 - x
		}
		indices[i] = x
	}
	return indices
}
