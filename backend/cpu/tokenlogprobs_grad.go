package cpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/internal/tokenlogprobs"
	"github.com/jxsl13/goai/tensor"
)

// TokenLogProbsAndGrad scores targets and differentiates the selected
// log probabilities. The caller supplies either a fixed cotangent or a
// callback that computes one from the scores. Unsupported layouts and
// dtypes return nil results for ordinary tape dispatch.
func (b *Backend) TokenLogProbsAndGrad(x *tensor.Tensor, targets []int, cot *tensor.Tensor, derive func(*tensor.Tensor) (*tensor.Tensor, error)) (*tensor.Tensor, *tensor.Tensor, error) {
	if b != std || x == nil || x.Device().Kind() != tensor.KindCPU || x.Ndim() != 2 ||
		x.Shape()[0] == 0 || x.Shape()[1] <= 1 || x.Strides()[1] != 1 || x.Strides()[0] < x.Shape()[1] ||
		x.Dtype() != tensor.F64 && x.Dtype() != tensor.F32 {
		return nil, nil, nil
	}
	rows, width := x.Shape()[0], x.Shape()[1]
	if len(targets) != rows {
		return nil, nil, fmt.Errorf("token scores: expected %d targets", rows)
	}
	for i, id := range targets {
		if id < 0 || id >= width {
			return nil, nil, fmt.Errorf("token scores: target[%d]=%d outside vocabulary %d", i, id, width)
		}
	}
	if derive != nil {
		targets = append([]int(nil), targets...)
	} else if cot == nil || cot.Dtype() != x.Dtype() || cot.Ndim() != 1 || cot.Numel() != rows {
		return nil, nil, fmt.Errorf("token scores: expected %d cotangents matching logits dtype", rows)
	}
	lp := tensor.New(x.Dtype(), tensor.Shape{rows})
	dx := tensor.New(x.Dtype(), x.Shape())
	var err error
	if x.Dtype() == tensor.F32 && vexpF32Fast {
		src, dst := x.Storage().F32()[x.Offset():], dx.Storage().F32()
		sums := make([]float32, rows)
		stride := x.Strides()[0]
		peaks := nativeTokenRows(lp.Storage().F32(), src, targets, width, stride, nil, dst, sums)
		if derive != nil {
			cot, err = derive(lp)
			if err != nil {
				return nil, nil, err
			}
			if cot == nil || cot.Dtype() != lp.Dtype() || !cot.Shape().Equal(lp.Shape()) {
				return nil, nil, fmt.Errorf("token scores: expected gradient matching log probabilities")
			}
		}
		parallelWork(rows, width, func(lo, hi int) {
			var batch tokenlogprobs.GradientBatch[float32]
			for i := lo; i < hi; i++ {
				batch.Add(dst[i*width:][:width], src[i*stride:][:width], peaks[i], targets[i], float32(cot.AtF64(i)), float64(sums[i]))
			}
			batch.Flush()
		})
	} else if x.Dtype() == tensor.F32 {
		err = scoreAndGrad(x.Storage().F32()[x.Offset():], lp.Storage().F32(), dx.Storage().F32(), targets, width, x.Strides()[0], lp, cot, derive, simd.ExpSumRoundedF32)
	} else {
		err = scoreAndGrad(x.Storage().F64()[x.Offset():], lp.Storage().F64(), dx.Storage().F64(), targets, width, x.Strides()[0], lp, cot, derive, simd.ExpSumF64Exact)
	}
	if err != nil {
		return nil, nil, err
	}
	return lp, dx, nil
}

// The dense output doubles as exponential storage. With a fixed cotangent
// finish each row while hot. Otherwise keep just a peak and sum per row
// until the objective supplies the token weights.
func scoreAndGrad[T float32 | float64](src, scores, dst []T, targets []int, width, stride int, lp, cot *tensor.Tensor, derive func(*tensor.Tensor) (*tensor.Tensor, error), rowSum func([]T, []T, T) float64) error {
	type state struct {
		peak tokenlogprobs.Peak[T]
		sum  float64
	}
	var saved []state
	if derive != nil {
		saved = make([]state, len(targets))
	}
	parallelWork(len(targets), width*8, func(lo, hi int) {
		var batch tokenlogprobs.GradientBatch[T]
		for i := lo; i < hi; i++ {
			row := src[i*stride:][:width]
			grad := dst[i*width:][:width]
			peak := tokenlogprobs.RowMax(row)
			sum := rowSum(grad, row, peak.Value)
			scores[i] = (row[targets[i]] - peak.Value) - T(math.Log(float64(T(sum))))
			if derive != nil {
				saved[i] = state{peak, sum}
			} else {
				batch.Add(grad, row, peak, targets[i], T(cot.AtF64(i)), sum)
			}
		}
		batch.Flush()
	})
	if derive == nil {
		return nil
	}
	g, err := derive(lp)
	if err != nil {
		return err
	}
	if g == nil || g.Dtype() != lp.Dtype() || !g.Shape().Equal(lp.Shape()) {
		return fmt.Errorf("token scores: expected gradient matching log probabilities")
	}
	parallelWork(len(targets), width, func(lo, hi int) {
		var batch tokenlogprobs.GradientBatch[T]
		for i := lo; i < hi; i++ {
			batch.Add(dst[i*width:][:width], src[i*stride:][:width], saved[i].peak, targets[i], T(g.AtF64(i)), saved[i].sum)
		}
		batch.Flush()
	})
	return nil
}
