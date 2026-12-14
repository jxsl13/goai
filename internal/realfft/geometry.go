package realfft

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Geometry describes the real and packed views of a transform.
type Geometry struct {
	Input                 *tensor.Tensor
	Output                tensor.Shape
	Planes, Height, Width int
	Norm                  backend.FFTNorm
	Inverse               bool
}

// Validate checks the packed layout and sizes before allocating scratch.
func Validate(in []*tensor.Tensor, attrs backend.FFT2Attrs, inverse bool) (Geometry, error) {
	if len(in) != 1 || in[0] == nil {
		return Geometry{}, fmt.Errorf("real FFT wants one input")
	}
	x := in[0]
	if dt := x.Dtype(); dt != tensor.F32 && dt != tensor.F64 {
		return Geometry{}, fmt.Errorf("real FFT wants f32 or f64, got %v", dt)
	}
	if attrs.Norm > backend.FFTOrtho {
		return Geometry{}, fmt.Errorf("real FFT: unknown normalization %d", attrs.Norm)
	}
	s := x.Shape()
	rank := len(s)
	var leading tensor.Shape
	var h, w int
	if inverse {
		if rank < 3 || s[rank-1] != 2 || attrs.Width < 1 || s[rank-2] != attrs.Width/2+1 {
			return Geometry{}, fmt.Errorf("irfft2 wants [..., H, W/2+1, 2] for width %d, got %v", attrs.Width, s)
		}
		h, w = s[rank-3], attrs.Width
		leading = s[:rank-3]
	} else {
		if rank < 2 || attrs.Width != 0 {
			return Geometry{}, fmt.Errorf("rfft2 wants [..., H, W] and no width override, got %v", s)
		}
		h, w = s[rank-2], s[rank-1]
		leading = s[:rank-2]
	}
	// Complex scratch uses two float64 values per packed frequency. Bound
	// the product from the innermost axes out so zero leading dimensions
	// cannot hide stride overflow.
	if h < 1 || w < 1 || h > math.MaxInt/32 || w > math.MaxInt/32 || h > math.MaxInt/16/(w/2+1) {
		return Geometry{}, fmt.Errorf("real FFT: invalid spatial size %dx%d", h, w)
	}
	bytes := 16 * h * (w/2 + 1)
	planes := 1
	for i := len(leading) - 1; i >= 0; i-- {
		dim := leading[i]
		if dim != 0 && bytes > math.MaxInt/dim {
			return Geometry{}, fmt.Errorf("real FFT: input shape %v exceeds addressable size", s)
		}
		bytes *= dim
		planes *= dim
	}
	out := make(tensor.Shape, len(leading), len(leading)+3)
	copy(out, leading)
	if inverse {
		out = append(out, h, w)
	} else {
		out = append(out, h, w/2+1, 2)
	}
	return Geometry{x, out, planes, h, w, attrs.Norm, inverse}, nil
}

// Scale returns the normalization applied once after both axes.
func (g Geometry) Scale() float64 {
	size := float64(g.Height) * float64(g.Width)
	switch g.Norm {
	case backend.FFTOrtho:
		return 1 / math.Sqrt(size)
	case backend.FFTForward:
		if !g.Inverse {
			return 1 / size
		}
	case backend.FFTBackward:
		if g.Inverse {
			return 1 / size
		}
	}
	return 1
}
