package cpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func crossEntropyExactCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("cpu: crossentropy wants (logits, targets), got %d inputs", len(in))
	}
	z, tg := in[0], in[1]
	if z.Ndim() != 2 || tg.Ndim() != 1 {
		return nil, fmt.Errorf("cpu: crossentropy needs logits rank-2 and targets rank-1, got %dD, %dD", z.Ndim(), tg.Ndim())
	}
	batch, classes := z.Shape()[0], z.Shape()[1]
	if tg.Shape()[0] != batch {
		return nil, fmt.Errorf("cpu: crossentropy targets len %d != batch %d", tg.Shape()[0], batch)
	}
	if batch == 0 {
		return nil, fmt.Errorf("cpu: crossentropy on empty batch")
	}
	pa, _ := attrs.(backend.CrossEntropyAttrs)
	if pa.LabelSmoothing < 0 || pa.LabelSmoothing >= 1 {
		return nil, fmt.Errorf("cpu: crossentropy label_smoothing %g out of [0,1)", pa.LabelSmoothing)
	}
	if pa.ZLoss < 0 {
		return nil, fmt.Errorf("cpu: crossentropy z_loss coefficient %g must be ≥ 0", pa.ZLoss)
	}
	if pa.Reduction > backend.ReductionNone {
		return nil, fmt.Errorf("cpu: crossentropy unknown reduction %d", uint8(pa.Reduction))
	}

	targets, kept := crossEntropyTargets(tg, batch, pa)
	for _, target := range targets {
		if !crossEntropyIgnored(pa, target) && (target < 0 || target >= classes) {
			return nil, fmt.Errorf("cpu: crossentropy target %d out of range [0,%d)", target, classes)
		}
	}
	shape := tensor.Shape{}
	if pa.Reduction == backend.ReductionNone {
		shape = tensor.Shape{batch}
	}
	out := tensor.NewOn(ctx.Device(), z.Dtype(), shape)
	storage, offset, stride := crossEntropyLogitsRows(z)
	if z.Dtype().IsFloat16() {
		halfCrossEntropyRows(out, storage.U16()[offset:], targets, classes, stride, kept, pa, nil)
	} else if z.Dtype() == tensor.F64 {
		crossEntropyExactRows(out.Storage().F64(), storage.F64()[offset:], targets, classes, stride, kept, pa)
	} else {
		crossEntropyExactRows(out.Storage().F32(), storage.F32()[offset:], targets, classes, stride, kept, pa)
	}
	return []*tensor.Tensor{out}, nil
}

// A row-major view can be read in place, even when it starts mid-buffer
// or has padding between rows.
func crossEntropyLogitsRows(z *tensor.Tensor) (*tensor.Storage, int, int) {
	if z.Strides()[1] != 1 || z.Strides()[0] < z.Shape()[1] {
		z = z.Contiguous()
	}
	return z.Storage(), z.Offset(), z.Strides()[0]
}

func crossEntropyTargets(tg *tensor.Tensor, batch int, pa backend.CrossEntropyAttrs) ([]int, int) {
	targets := make([]int, batch)
	kept := batch
	for i := range targets {
		targets[i] = int(tg.AtF64(i))
		if crossEntropyIgnored(pa, targets[i]) {
			kept--
		}
	}
	return targets, kept
}

func crossEntropyIgnored(pa backend.CrossEntropyAttrs, index int) bool {
	return pa.HasIgnoreIndex && index == pa.IgnoreIndex
}

func crossEntropyExactRows[T float32 | float64](out, logits []T, targets []int, classes, stride, retained int, pa backend.CrossEntropyAttrs) {
	type rowLoss struct{ base, logSumExp float64 }
	var losses []rowLoss
	if pa.Reduction != backend.ReductionNone {
		losses = make([]rowLoss, len(targets))
	}
	logitsF64, isF64 := any(logits).([]float64)
	logitsF32, _ := any(logits).([]float32)
	parallelWork(len(targets), 8*classes, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			target := targets[i]
			if crossEntropyIgnored(pa, target) {
				continue
			}
			row := logits[i*stride:][:classes]
			m := fmath.RowMax(row)
			var sum float64
			if isF64 {
				sum = simd.ExpSumF64Exact(nil, logitsF64[i*stride:][:classes], m)
			} else {
				sum = simd.ExpSumF32Exact(nil, logitsF32[i*stride:][:classes], m)
			}
			lse := m + math.Log(sum)
			base := lse - float64(row[target])
			if eps := pa.LabelSmoothing; eps != 0 {
				var rowSum float64
				for _, value := range row {
					rowSum += float64(value)
				}
				base = lse - (1-eps)*float64(row[target]) - (eps/float64(classes))*rowSum
			}
			if pa.Reduction == backend.ReductionNone {
				if zl := pa.ZLoss; zl != 0 {
					base += zl * lse * lse
				}
				out[i] = T(base)
				continue
			}
			losses[i] = rowLoss{base, lse}
		}
	})
	if pa.Reduction == backend.ReductionNone {
		return
	}
	// Match the reference order, with z-loss added separately after each
	// base loss. Skip ignored rows so they do not participate in that fold.
	var total float64
	for i, row := range losses {
		if crossEntropyIgnored(pa, targets[i]) {
			continue
		}
		total += row.base
		if zl := pa.ZLoss; zl != 0 {
			total += zl * row.logSumExp * row.logSumExp
		}
	}
	if pa.Reduction == backend.ReductionMean {
		total /= float64(retained)
	}
	out[0] = T(total)
}

func crossEntropyBackwardExactCPU(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("cpu: crossentropy-backward wants (z, targets, g), got %d inputs", len(in))
	}
	z, tg, g := in[0], in[1], in[2]
	if z.Ndim() != 2 || tg.Ndim() != 1 {
		return nil, fmt.Errorf("cpu: crossentropy-backward needs z rank-2 and targets rank-1, got %dD/%dD", z.Ndim(), tg.Ndim())
	}
	batch, classes := z.Shape()[0], z.Shape()[1]
	if tg.Shape()[0] != batch {
		return nil, fmt.Errorf("cpu: crossentropy-backward targets len %d != batch %d", tg.Shape()[0], batch)
	}
	pa, _ := attrs.(backend.CrossEntropyAttrs)
	targets, kept := crossEntropyTargets(tg, batch, pa)
	divisor := 1.0
	if pa.Reduction == backend.ReductionMean {
		divisor = float64(kept)
	}
	var rowGrad []float64
	var scalarGrad float64
	if pa.Reduction == backend.ReductionNone && g.Ndim() == 1 && g.Shape()[0] == batch {
		rowGrad = make([]float64, batch)
		for i := range rowGrad {
			rowGrad[i] = g.AtF64(i)
		}
	} else {
		scalarGrad = g.AtF64()
	}
	dz := tensor.NewOn(ctx.Device(), z.Dtype(), z.Shape())
	if kept == 0 || classes == 0 {
		return []*tensor.Tensor{dz}, nil
	}
	storage, offset, stride := crossEntropyLogitsRows(z)
	if z.Dtype().IsFloat16() {
		halfCrossEntropyRows(dz, storage.U16()[offset:], targets, classes, stride, kept, pa, &halfCEGradient{rows: rowGrad, scalar: scalarGrad, divisor: divisor})
	} else if z.Dtype() == tensor.F64 {
		dzs := dz.Storage().F64()
		crossEntropyExactGradRows(dzs, storage.F64()[offset:], dzs, targets, rowGrad, nil, classes, stride, scalarGrad, divisor, pa)
	} else {
		crossEntropyExactGradRows(dz.Storage().F32(), storage.F32()[offset:], nil, targets, rowGrad, nil, classes, stride, scalarGrad, divisor, pa)
	}
	return []*tensor.Tensor{dz}, nil
}

// A power-of-two batch divisor has an exact reciprocal. Otherwise
// retain the original divisor to avoid rounding twice.
func crossEntropyBatchFactor(divisor float64) (factor float64, multiply bool) {
	if frac, _ := math.Frexp(divisor); divisor >= 1 && frac == 0.5 {
		return 1 / divisor, true
	}
	return divisor, false
}

func crossEntropyExactGradRows[T float32 | float64](dst, logits []T, reuse []float64, targets []int, rowGrad, losses []float64, classes, stride int, scalarGrad, divisor float64, pa backend.CrossEntropyAttrs) {
	eps, zl := pa.LabelSmoothing, pa.ZLoss
	q0 := eps / float64(classes)
	factor, multiply := crossEntropyBatchFactor(divisor)
	logitsF64, isF64 := any(logits).([]float64)
	logitsF32, _ := any(logits).([]float32)
	dstF32, _ := any(dst).([]float32)
	parallelWork(len(targets), 8*classes, func(lo, hi int) {
		var scratch []float64
		if reuse == nil {
			buf := getF64Raw(classes)
			defer putF64(buf)
			scratch = *buf
		}
		for i := lo; i < hi; i++ {
			target := targets[i]
			if crossEntropyIgnored(pa, target) {
				continue
			}
			base := i * classes
			src, grad := logits[i*stride:][:classes], dst[base:][:classes]
			exp := scratch
			if reuse != nil {
				exp = reuse[base:][:classes]
			}
			var targetLogit float64
			if losses != nil {
				targetLogit = float64(src[target])
			}
			m := fmath.RowMax(src)
			var sum float64
			if isF64 {
				sum = simd.ExpSumF64Exact(exp, logitsF64[i*stride:][:classes], m)
			} else {
				sum = simd.ExpSumF32Exact(exp, logitsF32[i*stride:][:classes], m)
			}
			if losses != nil {
				losses[i] = m + math.Log(sum) - targetLogit
			}
			var lseTerm float64
			if zl != 0 {
				lseTerm = 2 * zl * (m + math.Log(sum))
			}
			g := scalarGrad
			if rowGrad != nil {
				g = rowGrad[i]
			}
			if crossEntropyPlainF32NEON && !isF64 && eps == 0 && zl == 0 && g == 1 &&
				tryCrossEntropyPlainGradientF32(dstF32[base:][:classes], exp, target, sum, divisor, factor, multiply) {
				continue
			}
			// Preserve the division by the exponential sum and perform
			// the batch scaling last, after rounding the upstream product.
			if multiply && sum > 0 && sum <= math.MaxFloat64 && target >= 0 && target < classes {
				// The FP64 path may overwrite exp in place.
				p := exp[target] / sum
				t := T(g * (p - (q0 + (1 - eps)) + lseTerm*p) / divisor)
				for j, e := range exp {
					p := e / sum
					grad[j] = T(g * (p - q0 + lseTerm*p) * factor)
				}
				grad[target] = t
				continue
			}
			// Keep the reference's float64 operation order and narrow only
			// when writing the finished gradient.
			for j, e := range exp {
				p := e / sum
				q := q0
				if j == target {
					q += 1 - eps
				}
				grad[j] = T(g * (p - q + lseTerm*p) / divisor)
			}
		}
	})
}
