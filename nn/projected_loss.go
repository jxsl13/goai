package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// LinearCrossEntropy projects hidden states [tokens,width] through a
// bias-free weight [width,vocab] and scores one target per token. Targets
// must already align with the prediction rows. [WithIgnoreIndex] lets
// the loss skip prompt and padding rows before projecting to logits.
// All CrossEntropy options apply, including per-token reduction.
func LinearCrossEntropy(ctx *backend.Context, hidden, weight, targets *tensor.Tensor, opts ...CEOption) (*tensor.Tensor, error) {
	return projectedLoss(ctx, hidden, weight, targets, false, opts)
}

// TiedCrossEntropy is LinearCrossEntropy with an embedding table in
// [vocab,width] layout. Pass the lookup table itself so the output and
// lookup gradients reach the same parameter.
func TiedCrossEntropy(ctx *backend.Context, hidden, table, targets *tensor.Tensor, opts ...CEOption) (*tensor.Tensor, error) {
	return projectedLoss(ctx, hidden, table, targets, true, opts)
}

func projectedLoss(ctx *backend.Context, h, w, targets *tensor.Tensor, tied bool, opts []CEOption) (*tensor.Tensor, error) {
	if h == nil || w == nil || targets == nil || h.Ndim() != 2 || w.Ndim() != 2 || targets.Ndim() != 1 || targets.Numel() != h.Shape()[0] {
		return nil, fmt.Errorf("nn: projected cross entropy needs hidden and weight matrices and one target per row")
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	var a backend.CrossEntropyAttrs
	for _, opt := range opts {
		opt(&a)
	}
	var ids *tensor.Tensor
	rows := targets.Numel()
	if a.HasIgnoreIndex && rows > 1 && canSelectLossRows(ctx) {
		var err error
		h, targets, ids, err = supervisedRows(ctx, h, targets, a.IgnoreIndex)
		if err != nil {
			return nil, err
		}
	}
	var logits *tensor.Tensor
	var err error
	if tied {
		logits, err = TiedProjection(ctx, h, w)
	} else {
		logits, err = exec1(ctx, backend.OpMatMul, nil, h, w)
	}
	if err != nil {
		return nil, err
	}
	// An empty projection gives the correct zero derivatives without
	// reading masked activations or multiplying an entire weight gradient
	// by zero. CrossEntropy requires at least one row, so append a single
	// ignored zero row and keep its normal validation and reduction rules.
	if ids != nil && ids.Numel() == 0 {
		dummy := tensor.New(logits.Dtype(), tensor.Shape{1, logits.Shape()[1]})
		logits, err = exec1(ctx, backend.OpConcat, backend.ConcatAttrs{Axis: 0}, logits, dummy)
		if err != nil {
			return nil, err
		}
		ids = tensor.New(tensor.F64, tensor.Shape{1})
	}
	var attrs backend.Attrs
	if len(opts) != 0 {
		attrs = a
	}
	loss, err := exec1(ctx, backend.OpCrossEntropy, attrs, logits, targets)
	if err != nil || ids == nil || a.Reduction != backend.ReductionNone {
		return loss, err
	}
	// Restore ignored positions in the public loss vector. The scatter's
	// VJP gathers the corresponding cotangents from a nonuniform seed.
	column, err := exec1(ctx, backend.OpReshape, backend.ReshapeAttrs{Shape: tensor.Shape{ids.Numel(), 1}}, loss)
	if err != nil {
		return nil, err
	}
	out, err := exec1(ctx, backend.OpEmbedBackward, nil, tensor.New(loss.Dtype(), tensor.Shape{rows, 1}), ids, column)
	if err != nil {
		return nil, err
	}
	return exec1(ctx, backend.OpReshape, backend.ReshapeAttrs{Shape: tensor.Shape{rows}}, out)
}

func canSelectLossRows(ctx *backend.Context) bool {
	if ctx.HasOpBackendOverrides() {
		return false
	}
	if ctx.Recorder == nil {
		return true
	}
	tape, ok := ctx.Recorder.(*autograd.Tape)
	return ok && !tape.AnomalyDetectionEnabled()
}

func supervisedRows(ctx *backend.Context, h, t *tensor.Tensor, ignore int) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	rows := t.Numel()
	kept := 0
	for i := range rows {
		if int(t.AtF64(i)) != ignore {
			kept++
		}
	}
	// Only the host kernels used here guarantee zero-sized projections
	// in both the forward pass and the gradient products.
	if kept == 0 && h.Dtype().IsFloat16() {
		// Half backends do not provide the empty projection's Concat.
		return h, t, nil, nil
	}
	if kept == 0 {
		switch ctx.Backend.Name() {
		case backend.CPU, backend.BLAS, backend.Ref:
		default:
			return h, t, nil, nil
		}
	}
	if kept == rows {
		return h, t, nil, nil
	}
	ids := tensor.New(tensor.F64, tensor.Shape{kept})
	labels := tensor.New(t.Dtype(), tensor.Shape{max(1, kept)})
	if kept == 0 {
		labels.SetF64(t.AtF64(0), 0)
	} else {
		positions := ids.Storage().F64()
		j := 0
		for i := range rows {
			v := t.AtF64(i)
			if int(v) == ignore {
				continue
			}
			positions[j] = float64(i)
			labels.SetF64(v, j)
			j++
		}
	}
	selected, err := exec1(ctx, backend.OpEmbed, nil, h, ids)
	return selected, labels, ids, err
}
