package spatialpad

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// MaxPoolShape validates the pooling window and returns its output shape.
// The caller supplies the default stride before planning or execution.
func MaxPoolShape(in []*tensor.Tensor, a backend.PoolAttrs) (*tensor.Tensor, tensor.Shape, error) {
	if len(in) != 1 || in[0] == nil || in[0].Ndim() != 4 {
		return nil, nil, fmt.Errorf("maxpool2d wants one x[N,C,H,W] input")
	}
	x := in[0]
	if x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64 {
		return nil, nil, fmt.Errorf("maxpool2d: unsupported dtype %v", x.Dtype())
	}
	if a.Kernel < 1 || a.Stride < 1 || a.Pad < 0 || a.Pad > a.Kernel/2 {
		return nil, nil, fmt.Errorf("maxpool2d invalid kernel %d, stride %d or pad %d", a.Kernel, a.Stride, a.Pad)
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	padding := 2 * a.Pad
	if max(h, w) > math.MaxInt-padding || min(h, w)+padding < a.Kernel {
		return nil, nil, fmt.Errorf("maxpool2d window %d is invalid for %dx%d with pad %d", a.Kernel, h, w, a.Pad)
	}
	shape := tensor.Shape{n, c, (h+padding-a.Kernel)/a.Stride + 1, (w+padding-a.Kernel)/a.Stride + 1}
	bytes := x.Dtype().Size()
	for _, size := range shape {
		if size != 0 && bytes > math.MaxInt/size {
			return nil, nil, fmt.Errorf("maxpool2d output %v exceeds addressable size", shape)
		}
		bytes *= size
	}
	return x, shape, nil
}

// MaxPoolInto computes max pooling with implicit negative-infinity padding.
// It scans valid pixels in row order with strict comparison, matching ref for
// ties, signed zeros, and NaNs. See MaxPoolShape for validation.
func MaxPoolInto(x, out *tensor.Tensor, a backend.PoolAttrs, run Runner) {
	if out.Numel() == 0 {
		return
	}
	x = x.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		src, dst := x.Storage().F32(), out.Storage().F32()
		if a.Kernel == 3 && a.Stride == 2 && a.Pad == 1 && maxPool3x3F32(run, src, dst, x.Shape(), out.Shape()) {
			return
		}
		maxPool(run, src, dst, x.Shape(), out.Shape(), a)
	case tensor.F64:
		maxPool(run, x.Storage().F64(), out.Storage().F64(), x.Shape(), out.Shape(), a)
	}
}

func maxPool[T float32 | float64](run Runner, in, out []T, input, output tensor.Shape, a backend.PoolAttrs) {
	h, w, oh, ow := input[2], input[3], output[2], output[3]
	k, s, p := a.Kernel, a.Stride, a.Pad
	if k == 2 && s == 2 && p == 0 {
		maxPool2x2(run, in, out, input, output)
		return
	}
	negInf := T(math.Inf(-1))
	// Only the valid taps contribute work, including when a large kernel covers
	// a tiny padded input. The output geometry already bounds the pixel count.
	work := oh * ow
	taps := min(k, h) * min(k, w)
	if taps > 0 && work <= math.MaxInt/output[0]/output[1]/taps {
		work *= taps
	}
	run.run(input[0]*input[1], work, func(lo, hi int) {
		for plane := lo; plane < hi; plane++ {
			src := in[plane*h*w : (plane+1)*h*w]
			dst := out[plane*oh*ow : (plane+1)*oh*ow]
			for oy := range oh {
				y := oy*s - p
				y0, y1 := max(0, y), min(h, y+k)
				row := dst[oy*ow : (oy+1)*ow]
				for ox := range ow {
					x := ox*s - p
					x0, x1 := max(0, x), min(w, x+k)
					best := negInf
					for iy := y0; iy < y1; iy++ {
						for _, v := range src[iy*w+x0 : iy*w+x1] {
							if v > best {
								best = v
							}
						}
					}
					row[ox] = best
				}
			}
		}
	})
}

// maxPool2x2 handles nonoverlapping windows without clipping or window loops.
func maxPool2x2[T float32 | float64](run Runner, in, out []T, input, output tensor.Shape) {
	h, w, oh, ow := input[2], input[3], output[2], output[3]
	negInf := T(math.Inf(-1))
	run.run(input[0]*input[1], oh*ow*4, func(lo, hi int) {
		for plane := lo; plane < hi; plane++ {
			src := in[plane*h*w : (plane+1)*h*w]
			dst := out[plane*oh*ow : (plane+1)*oh*ow]
			for oy := range oh {
				offset := 2 * oy * w
				top, bottom := src[offset:offset+2*ow], src[offset+w:offset+w+2*ow]
				row := dst[oy*ow : (oy+1)*ow]
				for ox := range row {
					i := 2 * ox
					best := negInf
					if v := top[i]; v > best {
						best = v
					}
					if v := top[i+1]; v > best {
						best = v
					}
					if v := bottom[i]; v > best {
						best = v
					}
					if v := bottom[i+1]; v > best {
						best = v
					}
					row[ox] = best
				}
			}
		}
	})
}
