package preference

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// KTO has a single policy vector and frozen binary feedback. Store
// sigmoid values, not weighted terms, when crossing a worker boundary.
// This keeps the original ordered multiply-add chain for the loss.
func kto[T float32 | float64](cfg backend.KTOAttrs, combined bool, in []*tensor.Tensor, seed *tensor.Tensor, dt tensor.Dtype) []*tensor.Tensor {
	x, r, labels := data[T](in[0], dt), data[T](in[1], dt), data[T](in[2], dt)
	n := len(x)

	var out []*tensor.Tensor
	var dx []T
	g := 1.0
	if seed != nil {
		g = seed.AtF64()
	}
	scale := g * cfg.Beta / float64(n)
	if seed != nil || combined {
		grad := tensor.New(dt, in[0].Shape())
		dx = data[T](grad, dt)
		out = []*tensor.Tensor{grad, nil, nil}
	}
	var scores []float64
	work := func(lo, hi int) float64 {
		var total float64
		var logits, exps [tile]float64
		for start := lo; start < hi; start += tile {
			size := min(tile, hi-start)
			for j := range size {
				i := start + j
				reward := cfg.Beta * (float64(x[i]) - float64(r[i]))
				z := reward - cfg.ZRef
				if labels[i] != 0 {
					z = cfg.ZRef - reward
				}
				logits[j], exps[j] = z, -math.Abs(z)
			}
			exp(exps[:size])
			for j, e := range exps[:size] {
				i := start + j
				s := 1 / (1 + e)
				if logits[j] < 0 {
					s = e / (1 + e)
				}
				weight, sign := cfg.LambdaU, scale
				if labels[i] != 0 {
					weight, sign = cfg.LambdaD, -scale
				}
				if dx != nil {
					dx[i] = T(sign * weight * s * (1 - s))
				}
				if scores != nil {
					scores[i] = s
				} else if seed == nil {
					total += weight * s
				}
			}
		}
		return total
	}
	var total float64
	if n < 8192 || runtime.GOMAXPROCS(0) == 1 {
		total = work(0, n)
	} else {
		if seed == nil {
			scores = scratch.Alloc(tensor.F64, n).([]float64)
			defer scratch.Free(scores)
		}
		parallel.Rows(n, func(lo, hi int) { work(lo, hi) })
		for i, s := range scores {
			weight := cfg.LambdaU
			if labels[i] != 0 {
				weight = cfg.LambdaD
			}
			total += weight * s
		}
	}
	if seed == nil {
		out = append(out, tensor.Full(in[0].Dtype(), tensor.Shape{}, total/float64(n)))
	}
	return out
}
