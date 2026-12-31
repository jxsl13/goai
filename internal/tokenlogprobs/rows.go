// Package tokenlogprobs computes selected log-softmax values and their
// logit gradients without retaining vocabulary-sized intermediates.
package tokenlogprobs

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// Kernel supplies CPU scheduling and optional native FP32 math. Its zero
// value runs the ordered reference calculation on a single thread.
type Kernel struct {
	Parallel func(int, int, func(int, int))
	Native32 func([]float32, []float32, []int, int, int, *tensor.Tensor)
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
	// Vocabulary lanes must be consecutive. Leave any row padding
	// outside the reduction and write the gradient densely.
	if x.Strides()[1] != 1 || x.Strides()[0] < width {
		x = x.Contiguous()
	}
	stride := x.Strides()[0]
	if x.Dtype() == tensor.F32 {
		src := x.Storage().F32()[x.Offset():][:(rows-1)*stride+width]
		if k.Native32 != nil {
			k.Native32(out.Storage().F32(), src, targets, width, stride, g)
		} else {
			compute(out.Storage().F32(), src, targets, width, stride, g, k.Parallel, simd.ExpSumRoundedF32)
		}
	} else {
		compute(out.Storage().F64(), x.Storage().F64()[x.Offset():], targets, width, stride, g, k.Parallel, simd.ExpSumF64Exact)
	}
	return []*tensor.Tensor{out}, nil
}

func compute[T float32 | float64](dst, src []T, targets []int, width, stride int, g *tensor.Tensor, schedule func(int, int, func(int, int)), rowSum func([]T, []T, T) float64) {
	work := func(lo, hi int) {
		var batch GradientBatch[T]
		for i := lo; i < hi; i++ {
			row := src[i*stride:][:width]
			var peak Peak[T]
			if schedule == nil {
				peak = scalarPeak(row)
			} else {
				peak = RowMax(row)
			}
			var grad []T
			if g != nil {
				grad = dst[i*width : (i+1)*width]
			}
			var sum float64
			if schedule == nil {
				for j, v := range row {
					e := T(math.Exp(float64(v - peak.Value)))
					if g != nil {
						grad[j] = e
					}
					sum += float64(e)
				}
			} else {
				sum = rowSum(grad, row, peak.Value)
			}
			target := targets[i]
			if g == nil {
				dst[i] = (row[target] - peak.Value) - T(math.Log(float64(T(sum))))
				continue
			}
			if schedule == nil {
				Gradient(grad, row, peak, target, T(g.AtF64(i)), sum)
			} else {
				batch.Add(grad, row, peak, target, T(g.AtF64(i)), sum)
			}
		}
		batch.Flush()
	}
	if schedule == nil {
		work(0, len(targets))
	} else {
		schedule(len(targets), 8*width, work)
	}
}

// Peak carries the first maximum index when the vector scan found it.
// A negative index asks Gradient to locate the first match itself.
type Peak[T float32 | float64] struct {
	Value T
	index int
}

// RowMax keeps the original NaN propagation and signed-zero tie rule.
func RowMax[T float32 | float64](x []T) Peak[T] {
	if i, ok := fmath.TryRowPeak(x); ok {
		return Peak[T]{x[i], i}
	}
	return scalarPeak(x)
}

func scalarPeak[T float32 | float64](x []T) Peak[T] {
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
	return Peak[T]{m, -1}
}

// Gradient replaces a row of stored exponentials with the logit gradient.
// Reproduce the intermediate rounding and first-maximum correction in the
// original Sub → Exp → Sum → Log reverse pass.
func Gradient[T float32 | float64](grad, row []T, peak Peak[T], target int, cot T, sum float64) {
	factor := T(-float64(cot) / float64(T(sum)))
	gradient(grad, row, peak, target, cot, factor)
}

func gradient[T float32 | float64](grad, row []T, peak Peak[T], target int, cot, factor T) {
	// Keep the target addition at its original position in the sum.
	correction := scaleSegment(grad[:target], factor, 0)
	grad[target] = (0 + cot) + T(grad[target]*factor)
	correction -= grad[target]
	correction = scaleSegment(grad[target+1:], factor, correction)
	correct(grad, row, peak, correction)
}

func scaleSegment[T float32 | float64](grad []T, factor, correction T) T {
	for j, e := range grad {
		value := 0 + T(e*factor)
		grad[j] = value
		correction -= value
	}
	return correction
}

func correct[T float32 | float64](grad, row []T, peak Peak[T], correction T) {
	if peak.index >= 0 {
		grad[peak.index] += correction
		return
	}
	for j, v := range row {
		if v == peak.Value {
			grad[j] += correction
			break
		}
	}
}
