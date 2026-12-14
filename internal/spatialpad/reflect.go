package spatialpad

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// ReflectInput validates the NCHW operands and computes the output shape.
func ReflectInput(in []*tensor.Tensor, pad backend.ReflectPad2DAttrs) (*tensor.Tensor, tensor.Shape, error) {
	if len(in) != 1 || in[0] == nil || in[0].Ndim() != 4 {
		return nil, nil, fmt.Errorf("reflect_pad2d wants one NCHW input")
	}
	x := in[0]
	if x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64 {
		return nil, nil, fmt.Errorf("reflect_pad2d wants f32 or f64 input, got %v", x.Dtype())
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	outH, okH := reflectSize(h, pad.Top, pad.Bottom)
	outW, okW := reflectSize(w, pad.Left, pad.Right)
	if !okH || !okW {
		return nil, nil, fmt.Errorf("reflect_pad2d pads %+v must be non-negative and smaller than input spatial size %dx%d", pad, h, w)
	}
	shape := tensor.Shape{n, c, outH, outW}
	bytes := x.Dtype().Size()
	for i := len(shape) - 1; i >= 0; i-- {
		dim := shape[i]
		if dim != 0 && bytes > math.MaxInt/dim {
			return nil, nil, fmt.Errorf("reflect_pad2d output %v exceeds addressable size", shape)
		}
		bytes *= dim
	}
	return x, shape, nil
}

func reflectSize(size, start, end int) (int, bool) {
	if start < 0 || start >= size || end < 0 || end >= size ||
		start > math.MaxInt-size || end > math.MaxInt-size-start {
		return 0, false
	}
	return size + start + end, true
}

// ReflectPad copies each original row and mirrors its spatial edges.
func ReflectPad(in []*tensor.Tensor, pad backend.ReflectPad2DAttrs, run Runner) (*tensor.Tensor, error) {
	x, shape, err := ReflectInput(in, pad)
	if err != nil {
		return nil, err
	}
	out := tensor.NewOn(x.Device(), x.Dtype(), shape)
	if out.Numel() == 0 {
		return out, nil
	}
	h, w := x.Shape()[2], x.Shape()[3]
	oh, ow := shape[2], shape[3]
	x = x.Contiguous()
	rows := out.Numel() / ow
	switch x.Dtype() {
	case tensor.F32:
		reflectRows(run, x.Storage().F32(), out.Storage().F32(), rows, h, w, oh, ow, pad)
	case tensor.F64:
		reflectRows(run, x.Storage().F64(), out.Storage().F64(), rows, h, w, oh, ow, pad)
	}
	return out, nil
}

func reflectRows[T float32 | float64](run Runner, src, dst []T, rows, h, w, oh, ow int, pad backend.ReflectPad2DAttrs) {
	run.run(rows, ow, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			plane, y := i/oh, i%oh-pad.Top
			if y < 0 {
				y = -y
			} else if y >= h {
				y = (h - 1) - (y - (h - 1))
			}
			row := src[(plane*h+y)*w:][:w]
			out := dst[i*ow:][:ow]
			for j := range pad.Left {
				out[j] = row[pad.Left-j]
			}
			copy(out[pad.Left:], row)
			for j := range pad.Right {
				out[pad.Left+w+j] = row[w-2-j]
			}
		}
	})
}
