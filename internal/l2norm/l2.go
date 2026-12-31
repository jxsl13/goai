// Package l2norm implements last-axis L2 normalization on host tensors.
package l2norm

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type scheduler func(int, int, func(int, int))

// Run computes normalized rows or, with an additional cotangent, their VJP.
func Run(ctx *backend.Context, in []*tensor.Tensor, eps float64, backward bool, parallel scheduler) ([]*tensor.Tensor, error) {
	n := 1
	if backward {
		n++
	}
	if len(in) != n || in[0] == nil || in[0].Ndim() == 0 {
		return nil, fmt.Errorf("l2 normalize: expected %d non-scalar operands", n)
	}
	x := in[0]
	if backward && (in[1] == nil || in[1].Dtype() != x.Dtype() || !in[1].Shape().Equal(x.Shape())) {
		return nil, fmt.Errorf("l2 normalize: cotangent must match input")
	}
	if x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64 {
		return nil, fmt.Errorf("l2 normalize: unsupported dtype %v", x.Dtype())
	}
	if parallel == nil {
		parallel = func(n, _ int, body func(int, int)) { body(0, n) }
	}
	out := tensor.NewOn(ctx.Device(), x.Dtype(), x.Shape())
	width := x.Shape()[x.Ndim()-1]
	if x.Numel() != 0 {
		src := x.Contiguous().Storage()
		if x.Dtype() == tensor.F32 {
			var g []float32
			if backward {
				g = in[1].Contiguous().Storage().F32()
			}
			rows(out.Storage().F32(), src.F32(), g, width, float32(eps), parallel)
		} else {
			var g []float64
			if backward {
				g = in[1].Contiguous().Storage().F64()
			}
			rows(out.Storage().F64(), src.F64(), g, width, eps, parallel)
		}
	}
	return []*tensor.Tensor{out}, nil
}

// Recompute one norm per row in backward instead of retaining the
// squared input. Keep the rounding points of Mul, Sum, Add and Sqrt.
func rows[T float32 | float64](dst, x, g []T, width int, eps T, parallel scheduler) {
	parallel(len(dst)/width, width*4, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			off := row * width
			src, out := x[off:][:width], dst[off:][:width]
			var ss float64
			for _, v := range src {
				ss += float64(T(v * v))
			}
			norm := T(math.Sqrt(float64(T(ss) + eps)))
			if g == nil {
				for i, v := range src {
					out[i] = v / norm
				}
				continue
			}
			cot := g[off:][:width]
			d := float64(norm)
			var dn T
			for i, v := range src {
				gv := float64(cot[i])
				out[i] = T(0 + gv/d)
				dn = T(float64(dn) - gv*float64(v)/(d*d))
			}
			// The square contributes twice, once from each operand of Mul(x,x).
			// Apply the two additions in tape order, including FP32 rounding.
			ds := T(float64(dn) / (2 * d))
			for i, v := range src {
				dx := T(ds * v)
				out[i] = T(out[i]+dx) + dx
			}
		}
	})
}
