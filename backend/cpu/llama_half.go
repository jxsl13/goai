package cpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/fmath"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func init() {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		std.add(backend.OpCrossEntropy, dt, crossEntropyExactCPU)
		std.add(backend.OpCrossEntropyBackward, dt, crossEntropyBackwardExactCPU)
		std.add(backend.OpEmbedBackward, dt, halfEmbedBackward)
	}
}

// Scatter in token order, rounding after every addition to a repeated row.
func halfEmbedBackward(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 3 {
		return nil, fmt.Errorf("cpu: embed backward expects table, indices and gradient")
	}
	table, ids, g := in[0], in[1], in[2]
	if table.Ndim() != 2 || ids.Ndim() != 1 || g.Dtype() != table.Dtype() || !g.Shape().Equal(tensor.Shape{ids.Numel(), table.Shape()[1]}) {
		return nil, fmt.Errorf("cpu: invalid half embedding gradient layout")
	}
	rows, d := table.Shape()[0], table.Shape()[1]
	out := tensor.NewOn(ctx.Device(), table.Dtype(), table.Shape())
	dst, src := halfInput(out), halfInput(g)
	add := halfBinary{dtype: table.Dtype()}
	for i := range ids.Numel() {
		r := int(ids.AtF64(i))
		if r < 0 || r >= rows {
			return nil, fmt.Errorf("cpu: embed backward index %d outside [0,%d)", r, rows)
		}
		row := dst[r*d:][:d]
		if d > 0 {
			add.apply(row, row, src[i*d:][:d])
		}
	}
	return []*tensor.Tensor{out}, nil
}

type halfCEGradient struct {
	losses          []float64
	rows            []float64
	scalar, divisor float64
}

// Widen only a worker's current vocabulary row. The backward pass saves
// its exact exponentials and reuses the logits buffer for the gradient.
func halfCrossEntropyRows(out *tensor.Tensor, logits []uint16, targets []int, classes, stride, kept int, pa backend.CrossEntropyAttrs, grad *halfCEGradient) {
	widen, narrow := half.WidenF16Words, half.NarrowF16Words
	if out.Dtype() == tensor.BF16 {
		widen, narrow = half.WidenBF16Words, half.NarrowBF16Words
	}
	type loss struct{ base, lse float64 }
	var losses []loss
	if grad == nil {
		losses = make([]loss, len(targets))
	}
	dst := halfInput(out)
	eps, zl := pa.LabelSmoothing, pa.ZLoss
	parallelWork(len(targets), 8*classes, func(lo, hi int) {
		buf := getF32Raw(classes)
		defer putF32(buf)
		row := *buf
		var exp []float64
		if grad != nil {
			scratch := getF64Raw(classes)
			defer putF64(scratch)
			exp = *scratch
		}
		for i := lo; i < hi; i++ {
			target := targets[i]
			if crossEntropyIgnored(pa, target) {
				continue
			}
			widen(row, logits[i*stride:][:classes])
			m := fmath.RowMax(row)
			sum := simd.ExpSumF32Exact(exp, row, m)
			if grad == nil {
				lse := m + math.Log(sum)
				base := lse - float64(row[target])
				if eps != 0 {
					var total float64
					for _, v := range row {
						total += float64(v)
					}
					base = lse - (1-eps)*float64(row[target]) - (eps/float64(classes))*total
				}
				losses[i] = loss{base, lse}
				continue
			}
			if grad.losses != nil {
				grad.losses[i] = m + math.Log(sum) - float64(row[target])
			}
			g := grad.scalar
			if grad.rows != nil {
				g = grad.rows[i]
			}
			dstRow := dst[i*classes:][:classes]
			divisor := grad.divisor
			if crossEntropyPlainF32NEON && eps == 0 && zl == 0 && g == 1 {
				factor, multiply := crossEntropyBatchFactor(divisor)
				if tryCrossEntropyPlainGradientF32(row, exp, target, sum, divisor, factor, multiply) {
					narrow(dstRow, row)
					continue
				}
			}
			var z float64
			if zl != 0 {
				z = 2 * zl * (m + math.Log(sum))
			}
			q0 := eps / float64(classes)
			for j, e := range exp {
				p := e / sum
				q := q0
				if j == target {
					q += 1 - eps
				}
				row[j] = float32(g * (p - q + z*p) / divisor)
			}
			narrow(dstRow, row)
		}
	})
	if grad != nil {
		return
	}
	var total float64
	for i, l := range losses {
		if crossEntropyIgnored(pa, targets[i]) {
			continue
		}
		if pa.Reduction == backend.ReductionNone {
			if zl != 0 {
				l.base += zl * l.lse * l.lse
			}
			out.SetF64(l.base, i)
			continue
		}
		total += l.base
		if zl != 0 {
			total += zl * l.lse * l.lse
		}
	}
	if pa.Reduction == backend.ReductionMean {
		total /= float64(kept)
	}
	if pa.Reduction != backend.ReductionNone {
		out.SetF64(total)
	}
}
