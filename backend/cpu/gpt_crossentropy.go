package cpu

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// GPTCanReusePrivateBuffers identifies CPU contexts without external
// recording or routing, where the model can reuse its private buffers.
func (b *Backend) GPTCanReusePrivateBuffers(ctx *backend.Context) bool {
	if b != std || ctx == nil || ctx.Recorder != nil || ctx.HasOpBackendOverrides() {
		return false
	}
	if ctx.Backend == b {
		return true
	}
	scope, ok := ctx.Backend.(*gptAttentionF64Backend)
	return ok && scope != nil && scope.Backend == b
}

// GPTCrossEntropyGradIntoLogits returns the mean cross-entropy for class-index
// targets and overwrites private logits with their gradient. A nil return leaves the inputs
// untouched so the caller can use the regular cross-entropy operation.
func (b *Backend) GPTCrossEntropyGradIntoLogits(ctx *backend.Context, logits, targets *tensor.Tensor) *tensor.Tensor {
	if !b.GPTCanReusePrivateBuffers(ctx) {
		return nil
	}
	return gptCrossEntropyGradIntoLogits(ctx, logits, targets)
}

func gptCrossEntropyGradIntoLogits(ctx *backend.Context, logits, targets *tensor.Tensor) *tensor.Tensor {
	if logits == nil || logits.Ndim() != 2 ||
		!logits.IsContiguous() || logits.Offset() != 0 || logits.Device().Kind() != tensor.KindCPU ||
		targets == nil || targets.Ndim() != 1 || targets.Device().Kind() != tensor.KindCPU ||
		logits.Storage() == targets.Storage() {
		return nil
	}
	dtype := logits.Dtype()
	if !dtype.IsFloat() {
		return nil
	}
	batch, classes := logits.Shape()[0], logits.Shape()[1]
	if batch == 0 || classes == 0 || targets.Shape()[0] != batch {
		return nil
	}
	attrs := backend.CrossEntropyAttrs{Reduction: backend.ReductionMean}
	ids, _ := crossEntropyTargets(targets, batch, attrs)
	for _, id := range ids {
		if id < 0 || id >= classes {
			return nil
		}
	}
	rows := make([]float64, batch)
	if dtype.IsFloat16() {
		halfCrossEntropyRows(logits, halfInput(logits), ids, classes, classes, batch, attrs, &halfCEGradient{losses: rows, scalar: 1, divisor: float64(batch)})
	} else if dtype == tensor.F64 {
		values := logits.Storage().F64()
		crossEntropyExactGradRows(values, values, values, ids, nil, rows, classes, classes, 1, float64(batch), attrs)
	} else if vexpF32Fast {
		values := logits.Storage().F32()
		gradient := crossEntropyGradScaleF32{scale: float32(1 / float64(batch))}
		parallelWork(batch, 8*classes, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				row := values[i*classes : (i+1)*classes : (i+1)*classes]
				maximum := rowMaxF32(row)
				chosen := row[ids[i]]
				sum := vexpRowToF32(row, row, maximum)
				rows[i] = (float64(maximum) + math.Log(float64(sum))) - float64(chosen)
				gradient.apply(row, ids[i], maximum, sum)
			}
		})
	} else {
		values := logits.Storage().F32()
		crossEntropyExactGradRows(values, values, nil, ids, nil, rows, classes, classes, 1, float64(batch), attrs)
	}
	var total float64
	for _, row := range rows {
		total += row
	}
	loss := tensor.NewOn(ctx.Device(), dtype, tensor.Shape{})
	loss.SetF64(total / float64(batch))
	return loss
}
