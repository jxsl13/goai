// Package spatialpad pads and crops the two spatial axes of NCHW tensors. The
// pooling kernels and their gradients share it so padded pooling has one
// definition: pad the input, pool without padding, and crop the gradient.
package spatialpad

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Pad returns x[N,C,H,W] with p elements of fill added on every spatial edge.
func Pad(x *tensor.Tensor, p int, fill float64) (*tensor.Tensor, error) {
	if x.Ndim() != 4 {
		return nil, fmt.Errorf("spatialpad: want x[N,C,H,W], got %v", x.Shape())
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	out := tensor.NewOn(x.Device(), x.Dtype(), tensor.Shape{n, c, h + 2*p, w + 2*p})
	xc := x.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		pad(xc.Storage().F32(), out.Storage().F32(), n*c, h, w, p, float32(fill))
	case tensor.F64:
		pad(xc.Storage().F64(), out.Storage().F64(), n*c, h, w, p, fill)
	default:
		return nil, fmt.Errorf("spatialpad: unsupported dtype %v", x.Dtype())
	}
	return out, nil
}

func pad[T float32 | float64](src, dst []T, planes, h, w, p int, fill T) {
	wp := w + 2*p
	if fill != 0 {
		for i := range dst {
			dst[i] = fill
		}
	}
	for pl := range planes {
		in := src[pl*h*w : (pl+1)*h*w]
		out := dst[pl*(h+2*p)*wp : (pl+1)*(h+2*p)*wp]
		for y := range h {
			copy(out[(y+p)*wp+p:(y+p)*wp+p+w], in[y*w:(y+1)*w])
		}
	}
}

// Crop removes p elements from every spatial edge of x[N,C,H,W].
func Crop(x *tensor.Tensor, p int) (*tensor.Tensor, error) {
	if x.Ndim() != 4 || x.Shape()[2] < 2*p || x.Shape()[3] < 2*p {
		return nil, fmt.Errorf("spatialpad: cannot crop %d from %v", p, x.Shape())
	}
	n, c, hp, wp := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	h, w := hp-2*p, wp-2*p
	out := tensor.NewOn(x.Device(), x.Dtype(), tensor.Shape{n, c, h, w})
	xc := x.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		crop(xc.Storage().F32(), out.Storage().F32(), n*c, h, w, p)
	case tensor.F64:
		crop(xc.Storage().F64(), out.Storage().F64(), n*c, h, w, p)
	default:
		return nil, fmt.Errorf("spatialpad: unsupported dtype %v", x.Dtype())
	}
	return out, nil
}

func crop[T float32 | float64](src, dst []T, planes, h, w, p int) {
	wp := w + 2*p
	for pl := range planes {
		in := src[pl*(h+2*p)*wp : (pl+1)*(h+2*p)*wp]
		out := dst[pl*h*w : (pl+1)*h*w]
		for y := range h {
			copy(out[y*w:(y+1)*w], in[(y+p)*wp+p:(y+p)*wp+p+w])
		}
	}
}

// PoolInput applies PoolAttrs.Pad the way PyTorch's MaxPool2d and AvgPool2d do
// (count_include_pad=True): max pooling pads with −Inf, average pooling with
// zeros, and the window count stays Kernel². It returns the padded input and
// the attributes with Pad cleared, so the caller can pool without padding.
// Like PyTorch, Pad may be at most half the kernel.
func PoolInput(x *tensor.Tensor, attrs backend.Attrs, isMax bool) (*tensor.Tensor, backend.Attrs, error) {
	pa, _ := attrs.(backend.PoolAttrs)
	if pa.Pad == 0 {
		return x, attrs, nil
	}
	if pa.Pad < 0 || 2*pa.Pad > pa.Kernel {
		return nil, nil, fmt.Errorf("pool pad %d must be between 0 and half the kernel %d", pa.Pad, pa.Kernel)
	}
	fill := 0.0
	if isMax {
		fill = math.Inf(-1)
	}
	xp, err := Pad(x, pa.Pad, fill)
	if err != nil {
		return nil, nil, err
	}
	pa.Pad = 0
	return xp, pa, nil
}
