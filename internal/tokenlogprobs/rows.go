// Package tokenlogprobs computes selected log-softmax values and their
// logit gradients without retaining vocabulary-sized intermediates.
package tokenlogprobs

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// Kernel supplies CPU scheduling and optional native FP32 math. Its zero
// value runs the ordered reference calculation on a single thread.
type Kernel struct {
	Parallel func(int, int, func(int, int))
	Native32 func([]float32, []float32, []int, int, *tensor.Tensor)
}

// Run validates the entire request before any worker indexes a target.
// A nil scheduler computes rows serially for the reference backend.
func (k Kernel) Run(ctx *backend.Context, in []*tensor.Tensor, backward bool) ([]*tensor.Tensor, error) {
	want := 2
	if backward {
		want++
	}
	if len(in) != want {
		return nil, fmt.Errorf("token log probabilities: expected %d inputs, got %d", want, len(in))
	}
	x, ids := in[0], in[1]
	if x.Ndim() != 2 || ids.Ndim() != 1 || ids.Numel() != x.Shape()[0] || x.Shape()[1] == 0 {
		return nil, fmt.Errorf("token log probabilities: invalid logits %v and targets %v", x.Shape(), ids.Shape())
	}
	rows, width := x.Shape()[0], x.Shape()[1]
	targets := make([]int, rows)
	for i := range targets {
		v := ids.AtF64(i)
		if !(v >= 0 && v < float64(width)) || v != math.Trunc(v) {
			return nil, fmt.Errorf("token log probabilities: target[%d]=%v outside vocabulary %d", i, v, width)
		}
		targets[i] = int(v)
	}
	shape := ids.Shape()
	var g *tensor.Tensor
	if backward {
		g = in[2]
		if g.Dtype() != x.Dtype() || !g.Shape().Equal(shape) {
			return nil, fmt.Errorf("token log probabilities: expected %v cotangent of shape %v", x.Dtype(), shape)
		}
		shape = x.Shape()
	}
	out := tensor.NewOn(ctx.Device(), x.Dtype(), shape)
	if rows == 0 {
		return []*tensor.Tensor{out}, nil
	}
	if !x.IsContiguous() {
		x = x.Contiguous()
	}
	if x.Dtype() == tensor.F32 {
		src := x.Storage().F32()[x.Offset():][:x.Numel()]
		if k.Native32 != nil {
			k.Native32(out.Storage().F32(), src, targets, width, g)
		} else {
			compute(out.Storage().F32(), src, targets, width, g, k.Parallel, simd.ExpSumRoundedF32)
		}
	} else {
		compute(out.Storage().F64(), x.Storage().F64()[x.Offset():], targets, width, g, k.Parallel, simd.ExpSumF64Exact)
	}
	return []*tensor.Tensor{out}, nil
}

func compute[T float32 | float64](dst, src []T, targets []int, width int, g *tensor.Tensor, schedule func(int, int, func(int, int)), rowSum func([]T, []T, T) float64) {
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := src[i*width : (i+1)*width]
			peak := RowMax(row)
			var grad []T
			if g != nil {
				grad = dst[i*width : (i+1)*width]
			}
			var sum float64
			if schedule == nil {
				for j, v := range row {
					e := T(math.Exp(float64(v - peak)))
					if g != nil {
						grad[j] = e
					}
					sum += float64(e)
				}
			} else {
				sum = rowSum(grad, row, peak)
			}
			target := targets[i]
			if g == nil {
				dst[i] = (row[target] - T(peak)) - T(math.Log(float64(T(sum))))
				continue
			}
			Gradient(grad, row, peak, target, T(g.AtF64(i)), sum)
		}
	}
	if schedule == nil {
		work(0, len(targets))
	} else {
		schedule(len(targets), 8*width, work)
	}
}

// RowMax finds the largest logit. Independent maxima reduce the dependency chain across a wide vocabulary.
func RowMax[T float32 | float64](x []T) T {
	a := T(math.Inf(-1))
	b, c, d := a, a, a
	j := 0
	for ; j+3 < len(x); j += 4 {
		a = max(a, x[j])
		b = max(b, x[j+1])
		c = max(c, x[j+2])
		d = max(d, x[j+3])
	}
	m := max(a, b, c, d)
	for _, v := range x[j:] {
		m = max(m, v)
	}
	return m
}

// Gradient replaces a row of stored exponentials with the logit gradient.
// Reproduce the intermediate rounding and first-maximum correction in the
// original Sub → Exp → Sum → Log reverse pass.
func Gradient[T float32 | float64](grad, row []T, peak T, target int, cot T, sum float64) {
	factor := T(-float64(cot) / float64(T(sum)))
	var correction T
	for j, e := range grad {
		var gathered T
		if j == target {
			gathered += cot
		}
		value := gathered + T(e*factor)
		grad[j] = value
		correction -= value
	}
	for j, v := range row {
		if v == peak {
			grad[j] += correction
			break
		}
	}
}
