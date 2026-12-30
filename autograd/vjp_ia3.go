package autograd

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// (IA)³ rescale VJP (Liu et al. 2022, §R122). For y[...,j] = x[...,j]·l[j]:
//
// dx[...,j] = g[...,j]·l[j]
// dl[j]     = Σ_rows g[row,j]·x[row,j]
func init() {
	RegisterVJP(backend.OpIA3, func(_ *backend.Context, in, _ []*tensor.Tensor, _ backend.Attrs, g *tensor.Tensor) ([]*tensor.Tensor, error) {
		return ia3Grad(in, g, true, true), nil
	})
}

// Frozen activations are still inputs to the scale derivative. Avoid
// allocating their gradient when only the adapter is being trained.
func ia3Grad(in []*tensor.Tensor, g *tensor.Tensor, needX, needScale bool) []*tensor.Tensor {
	x, l := in[0], in[1]
	d := x.Shape()[x.Ndim()-1]
	rows := x.Numel() / d
	var dx, dl *tensor.Tensor
	if needX {
		dx = tensor.New(x.Dtype(), x.Shape())
	}
	if needScale {
		dl = tensor.New(l.Dtype(), l.Shape())
	}
	if x.Dtype() == l.Dtype() && x.Dtype() == g.Dtype() {
		switch x.Dtype() {
		case tensor.F32:
			var xs, ls, dxs, dls []float32
			if needX {
				ls = l.Contiguous().Storage().F32()
				dxs = dx.Storage().F32()
			}
			if needScale {
				xs = x.Contiguous().Storage().F32()
				dls = dl.Storage().F32()
			}
			ia3Rows(xs, ls, g.Contiguous().Storage().F32(), dxs, dls, rows, d)
			return []*tensor.Tensor{dx, dl}
		case tensor.F64:
			var xs, ls, dxs, dls []float64
			if needX {
				ls = l.Contiguous().Storage().F64()
				dxs = dx.Storage().F64()
			}
			if needScale {
				xs = x.Contiguous().Storage().F64()
				dls = dl.Storage().F64()
			}
			ia3Rows(xs, ls, g.Contiguous().Storage().F64(), dxs, dls, rows, d)
			return []*tensor.Tensor{dx, dl}
		}
	}
	for j := range d {
		var sum float64
		for r := range rows {
			idx := tensor.Unravel(r*d+j, x.Shape())
			gv := g.AtF64(idx...)
			if needX {
				dx.SetF64(gv*l.AtF64(j), idx...)
			}
			if needScale {
				sum += gv * x.AtF64(idx...)
			}
		}
		if needScale {
			dl.SetF64(sum, j)
		}
	}
	return []*tensor.Tensor{dx, dl}
}

// Each worker owns a band of features so each sum visits the rows
// in the original order. Never round a partial sum to FP32.
func ia3Rows[T float32 | float64](x, l, g, dx, dl []T, rows, d int) {
	if dl == nil {
		ia3Bands(rows, d, func(lo, hi int) {
			for r := lo; r < hi; r++ {
				start := r * d
				ia3Scale(dx[start:][:d], g[start:][:d], l)
			}
		})
		return
	}
	acc := make([]float64, d)
	ia3Bands(d, rows, func(lo, hi int) {
		sums := acc[lo:hi]
		for r := range rows {
			base := r * d
			inputs := x[base+lo : base+hi]
			grad := g[base+lo : base+hi]
			if dx != nil {
				ia3Scale(dx[base+lo:base+hi], grad, l[lo:hi])
			}
			if gf, ok := any(grad).([]float32); ok {
				simd.AccumulateRowF32(sums, gf, any(inputs).([]float32))
			} else {
				for j, v := range grad {
					sums[j] += float64(v) * float64(inputs[j])
				}
			}
		}
		for j, v := range sums {
			dl[lo+j] = T(v)
		}
	})
}

func ia3Scale[T float32 | float64](dst, grad, scale []T) {
	if gf, ok := any(grad).([]float32); ok {
		simd.ScaleRowF32(any(dst).([]float32), gf, any(scale).([]float32))
		return
	}
	for j, v := range grad {
		dst[j] = v * scale[j]
	}
}

func ia3Bands(n, work int, body func(int, int)) {
	if n*work < 1<<15 {
		body(0, n)
		return
	}
	parallel.Rows(n, body)
}
