package nn

import (
	"math"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

func mergeTIES(base *tensor.Tensor, models [][]*tensor.Tensor, index, keep int, lambda float64, split bool) *tensor.Tensor {
	n := base.Numel()
	out := tensor.New(base.Dtype(), base.Shape())
	var trimmed [][]float64
	if keep < n {
		trimmed = make([][]float64, len(models))
		task := func(lo, hi int) {
			var buf, tmp [stepTile]float64
			for m := lo; m < hi; m++ {
				tau := make([]float64, n)
				for i := 0; i < n; i += stepTile {
					end := min(n, i+stepTile)
					b := mergeValues(base, i, end, buf[:end-i])
					x := mergeValues(models[m][index], i, end, tmp[:end-i])
					for j, v := range x {
						tau[i+j] = v - b[j]
					}
				}
				trimTIES(tau, keep)
				trimmed[m] = tau
			}
		}
		if split && n >= 1<<15 {
			parallel.Rows(len(models), task)
		} else {
			task(0, len(models))
		}
	}
	merge := func(lo, hi int) {
		var buf, tmp [stepTile]float64
		for i := lo; i < hi; i += stepTile {
			end := min(hi, i+stepTile)
			b := mergeValues(base, i, end, buf[:end-i])
			var votes [stepTile]tiesVote
			for m := range models {
				if trimmed != nil {
					for j, v := range trimmed[m][i:end] {
						votes[j].add(v)
					}
				} else {
					x := mergeValues(models[m][index], i, end, tmp[:end-i])
					for j, v := range x {
						votes[j].add(v - b[j])
					}
				}
			}
			for j, x := range b {
				tmp[j] = x + lambda*votes[j].mean()
			}
			mergeStore(out, i, end, tmp[:end-i])
		}
	}
	if split && n >= 1<<15 {
		parallel.Rows(n, merge)
	} else {
		merge(0, n)
	}
	return out
}

// Accumulate the election and both candidate means in model order.
// Keep an independent total because regrouping by sign changes rounding.
type tiesVote struct {
	total  float64
	sums   [2]float64
	counts [2]int
}

func (v *tiesVote) add(x float64) {
	v.total += x
	sign := math.Float64bits(x) >> 63
	v.sums[sign] += x
	// Both signed zeros are absent from the disjoint mean.
	n := v.counts[sign]
	if x != 0 {
		n++
	}
	v.counts[sign] = n
}

func (v *tiesVote) mean() float64 {
	sign := math.Float64bits(v.total) >> 63
	if v.total == 0 || v.counts[sign] == 0 {
		return 0
	}
	return v.sums[sign] / float64(v.counts[sign])
}

func mergeValues(p *tensor.Tensor, lo, hi int, buf []float64) []float64 {
	if x := flatF64(p); x != nil {
		return x[lo:hi]
	}
	if p.IsContiguous() || p.Ndim() == 2 {
		if p.Dtype() == tensor.F64 {
			foldRange[float64](p, buf, lo, hi, foldSnapshot, 0)
		} else {
			foldRange[float32](p, buf, lo, hi, foldSnapshot, 0)
		}
		return buf
	}
	for j := range buf {
		buf[j] = p.AtF64(tensor.Unravel(lo+j, p.Shape())...)
	}
	return buf
}

func mergeStore(p *tensor.Tensor, lo, hi int, values []float64) {
	if x := flatF64(p); x != nil {
		copy(x[lo:hi], values)
		return
	}
	if x := flatF32(p); x != nil {
		accumMeanF32(x[lo:hi], values, 1)
		return
	}
	var buf [stepTile]float32
	accumMeanF32(buf[:hi-lo], values, 1)
	storeStepTile(p, lo, hi, buf[:hi-lo])
}
