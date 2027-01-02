package cpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		std.add(backend.OpRMSNorm, dt, rmsNormKernelCPU)
		std.add(backend.OpRMSNormBackward, dt, rmsNormBackwardKernelCPU)
	}
}

// Stream rows through worker-local FP32 buffers. Widening is exact and
// reductions stay in FP64 until the final store to half storage.
func rmsHalf(x, gamma, up, out, dgamma *tensor.Tensor, rows, d int, eps float64) {
	widen, narrow := half.WidenF16Words, half.NarrowF16Words
	if x.Dtype() == tensor.BF16 {
		widen, narrow = half.WidenBF16Words, half.NarrowBF16Words
	}
	xs, ys := halfInput(x), halfInput(out)
	weights := getF32Raw(d)
	defer putF32(weights)
	gm := *weights
	widen(gm, halfInput(gamma))
	var us []uint16
	var inv []float64
	if up != nil {
		us = halfInput(up)
		inv = make([]float64, rows)
	}
	parallelWork(rows, 4*d, func(lo, hi int) {
		scratch := getF32Raw(2 * d)
		defer putF32(scratch)
		xr, ur := (*scratch)[:d], (*scratch)[d:]
		for r := lo; r < hi; r++ {
			base := r * d
			widen(xr, xs[base:][:d])
			var ms float64
			if up == nil {
				for _, v := range xr {
					ms += float64(v) * float64(v)
				}
				iv := 1 / math.Sqrt(ms/float64(d)+eps)
				for j, v := range xr {
					xr[j] = float32(float64(v) * iv * float64(gm[j]))
				}
			} else {
				widen(ur, us[base:][:d])
				var dot float64
				for j, v := range xr {
					ms += float64(v) * float64(v)
					dot += float64(ur[j]) * float64(gm[j]) * float64(v)
				}
				iv := 1 / math.Sqrt(ms/float64(d)+eps)
				inv[r] = iv
				for j, v := range xr {
					a := float64(ur[j]) * float64(gm[j])
					xr[j] = float32(iv * (a - float64(v)*iv*iv*dot/float64(d)))
				}
			}
			narrow(ys[base:][:d], xr)
		}
	})
	if up == nil {
		return
	}
	// Each block owns disjoint columns and visits rows in reference order.
	dg := halfInput(dgamma)
	parallelWork((d+normColBlock-1)/normColBlock, 3*rows*normColBlock, func(lo, hi int) {
		var a, b [normColBlock]float32
		var sums [normColBlock]float64
		for block := lo; block < hi; block++ {
			j := block * normColBlock
			n := min(normColBlock, d-j)
			acc := sums[:n]
			clear(acc)
			for r, iv := range inv {
				start := r*d + j
				widen(a[:n], xs[start:][:n])
				widen(b[:n], us[start:][:n])
				for i := range acc {
					acc[i] += float64(float64(b[i]) * float64(a[i]) * iv)
				}
			}
			for i, v := range acc {
				a[i] = float32(v)
			}
			narrow(dg[j:][:n], a[:n])
		}
	})
}

func checkRMSDtypes(in []*tensor.Tensor) error {
	for _, t := range in[1:] {
		if t.Dtype() != in[0].Dtype() && (in[0].Dtype().IsFloat16() || t.Dtype().IsFloat16()) {
			return fmt.Errorf("cpu: half RMSNorm requires matching dtypes")
		}
	}
	return nil
}
