package spatialpad

import (
	"fmt"
	"math"
	"math/bits"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Tap is one source contribution to an output coordinate along one axis: the
// output reads Weight·src[Index].
type Tap struct {
	Index  int
	Weight float64
}

// UpsampleTaps returns, for every output coordinate along an axis of length in
// resized to out, its one (nearest) or two (bilinear) source taps. The forward
// kernels and the gradient use the same taps, so they cannot disagree.
func UpsampleTaps(in, out int, mode backend.UpsampleMode) ([][2]Tap, error) {
	if in < 1 || out < 1 {
		return nil, fmt.Errorf("upsample from %d to %d", in, out)
	}
	taps := make([][2]Tap, out)
	scale := float64(in) / float64(out)
	for d := range taps {
		switch mode {
		case backend.UpsampleNearest:
			hi, lo := bits.Mul64(uint64(d), uint64(in))
			index, _ := bits.Div64(hi, lo, uint64(out))
			i := int(index) // exact ⌊d·in/out⌋
			taps[d] = [2]Tap{{i, 1}, {i, 0}}
		case backend.UpsampleBilinear:
			src := (float64(d)+0.5)*scale - 0.5
			if src < 0 {
				src = 0
			}
			i0 := int(src)
			i1 := min(i0+1, in-1)
			l1 := src - float64(i0)
			taps[d] = [2]Tap{{i0, 1 - l1}, {i1, l1}}
		default:
			return nil, fmt.Errorf("unknown upsample mode %d", mode)
		}
	}
	return taps, nil
}

// Runner splits [0,n) into ranges and calls body on each; workPerItem is the
// estimated cost of one item. A nil Runner runs body once over the whole range.
type Runner func(n, workPerItem int, body func(lo, hi int))

func (r Runner) run(n, work int, body func(lo, hi int)) {
	if r == nil {
		body(0, n)
		return
	}
	r(n, work, body)
}

// UpsampleShape validates the resize geometry before allocating output or taps.
func UpsampleShape(x *tensor.Tensor, ua backend.UpsampleAttrs) (tensor.Shape, error) {
	if x == nil || x.Ndim() != 4 {
		return nil, fmt.Errorf("upsample2d wants x[N,C,H,W]")
	}
	dtype := x.Dtype()
	if dtype != tensor.F32 && dtype != tensor.F64 {
		return nil, fmt.Errorf("upsample2d: unsupported dtype %v", dtype)
	}
	if min(x.Shape()[2], x.Shape()[3], ua.OutH, ua.OutW) < 1 {
		return nil, fmt.Errorf("upsample2d invalid spatial sizes %v to %dx%d", x.Shape(), ua.OutH, ua.OutW)
	}
	if ua.Mode != backend.UpsampleNearest && ua.Mode != backend.UpsampleBilinear {
		return nil, fmt.Errorf("unknown upsample mode %d", ua.Mode)
	}
	shape := tensor.Shape{x.Shape()[0], x.Shape()[1], ua.OutH, ua.OutW}
	bytes := dtype.Size()
	for i := len(shape) - 1; i >= 0; i-- {
		if shape[i] != 0 && bytes > math.MaxInt/shape[i] {
			return nil, fmt.Errorf("upsample2d output %v exceeds addressable size", shape)
		}
		bytes *= shape[i]
	}
	return shape, nil
}

// Upsample resizes x[N,C,H,W] to attrs.OutH×attrs.OutW. Each output sums its
// taps in (row tap, column tap) order in float64 and rounds once.
func Upsample(x *tensor.Tensor, ua backend.UpsampleAttrs, run Runner) (*tensor.Tensor, error) {
	shape, err := UpsampleShape(x, ua)
	if err != nil {
		return nil, err
	}
	n, c, h, w := x.Shape()[0], x.Shape()[1], x.Shape()[2], x.Shape()[3]
	out := tensor.NewOn(x.Device(), x.Dtype(), shape)
	if out.Numel() == 0 {
		return out, nil
	}
	if doubleNearest(h, w, ua) {
		xc := x.Contiguous()
		if x.Dtype() == tensor.F32 {
			copyDoubleNearest(run, xc.Storage().F32(), out.Storage().F32(), n*c*h, w)
		} else {
			copyDoubleNearest(run, xc.Storage().F64(), out.Storage().F64(), n*c*h, w)
		}
		return out, nil
	}
	ty, err := UpsampleTaps(h, ua.OutH, ua.Mode)
	if err != nil {
		return nil, err
	}
	tx, err := UpsampleTaps(w, ua.OutW, ua.Mode)
	if err != nil {
		return nil, err
	}
	xc := x.Contiguous()
	switch x.Dtype() {
	case tensor.F32:
		upsample(run, xc.Storage().F32(), out.Storage().F32(), n*c, h, w, ty, tx, ua.Mode == backend.UpsampleNearest)
	case tensor.F64:
		upsample(run, xc.Storage().F64(), out.Storage().F64(), n*c, h, w, ty, tx, ua.Mode == backend.UpsampleNearest)
	default:
		return nil, fmt.Errorf("upsample2d: unsupported dtype %v", x.Dtype())
	}
	return out, nil
}

func doubleNearest(h, w int, a backend.UpsampleAttrs) bool {
	return a.Mode == backend.UpsampleNearest &&
		a.OutH%2 == 0 && a.OutH/2 == h && a.OutW%2 == 0 && a.OutW/2 == w
}

func copyDoubleNearest[T float32 | float64](run Runner, src, dst []T, rows, width int) {
	run.run(rows, 4*width, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			from := src[i*width:][:width]
			pair := dst[i*4*width:][:4*width]
			first := pair[:2*width]
			for j, v := range from {
				first[2*j], first[2*j+1] = v, v
			}
			copy(pair[2*width:], first)
		}
	})
}

func upsample[T float32 | float64](run Runner, src, dst []T, planes, h, w int, ty, tx [][2]Tap, nearest bool) {
	oh, ow := len(ty), len(tx)
	run.run(planes, oh*ow*4, func(lo, hi int) {
		for pl := lo; pl < hi; pl++ {
			in := src[pl*h*w : (pl+1)*h*w]
			out := dst[pl*oh*ow : (pl+1)*oh*ow]
			for oy, ry := range ty {
				r0 := in[ry[0].Index*w : (ry[0].Index+1)*w]
				row := out[oy*ow : (oy+1)*ow]
				if nearest {
					for ox, cx := range tx {
						row[ox] = r0[cx[0].Index]
					}
					continue
				}
				r1 := in[ry[1].Index*w : (ry[1].Index+1)*w]
				for ox, cx := range tx {
					// Round each product before summing so inlining cannot give
					// the CPU and reference calls different FMA reductions.
					upper := float64(cx[0].Weight*float64(r0[cx[0].Index])) + float64(cx[1].Weight*float64(r0[cx[1].Index]))
					lower := float64(cx[0].Weight*float64(r1[cx[0].Index])) + float64(cx[1].Weight*float64(r1[cx[1].Index]))
					v := float64(ry[0].Weight*upper) + float64(ry[1].Weight*lower)
					row[ox] = T(v)
				}
			}
		}
	})
}

// UpsampleGrad is the adjoint of Upsample: it scatters g[N,C,OutH,OutW] back
// onto the input grid of size h×w through the same taps.
func UpsampleGrad(g *tensor.Tensor, h, w int, ua backend.UpsampleAttrs, run Runner) (*tensor.Tensor, error) {
	if g.Ndim() != 4 {
		return nil, fmt.Errorf("upsample2d gradient wants g[N,C,H,W], got %v", g.Shape())
	}
	ty, err := UpsampleTaps(h, ua.OutH, ua.Mode)
	if err != nil {
		return nil, err
	}
	tx, err := UpsampleTaps(w, ua.OutW, ua.Mode)
	if err != nil {
		return nil, err
	}
	n, c := g.Shape()[0], g.Shape()[1]
	gx := tensor.NewOn(g.Device(), g.Dtype(), tensor.Shape{n, c, h, w})
	gc := g.Contiguous()
	switch g.Dtype() {
	case tensor.F32:
		upsampleGrad(run, gc.Storage().F32(), gx.Storage().F32(), n*c, h, w, ty, tx, ua.Mode == backend.UpsampleNearest)
	case tensor.F64:
		upsampleGrad(run, gc.Storage().F64(), gx.Storage().F64(), n*c, h, w, ty, tx, ua.Mode == backend.UpsampleNearest)
	default:
		return nil, fmt.Errorf("upsample2d gradient: unsupported dtype %v", g.Dtype())
	}
	return gx, nil
}

func upsampleGrad[T float32 | float64](run Runner, gs, gxs []T, planes, h, w int, ty, tx [][2]Tap, nearest bool) {
	oh, ow := len(ty), len(tx)
	run.run(planes, oh*ow*4, func(lo, hi int) {
		acc := make([]float64, h*w)
		for pl := lo; pl < hi; pl++ {
			clear(acc)
			g := gs[pl*oh*ow : (pl+1)*oh*ow]
			for oy, ry := range ty {
				for ox, cx := range tx {
					v := float64(g[oy*ow+ox])
					if nearest {
						acc[ry[0].Index*w+cx[0].Index] += v
						continue
					}
					for _, a := range ry {
						for _, b := range cx {
							acc[a.Index*w+b.Index] += a.Weight * b.Weight * v
						}
					}
				}
			}
			out := gxs[pl*h*w : (pl+1)*h*w]
			for i, v := range acc {
				out[i] = T(v)
			}
		}
	})
}
