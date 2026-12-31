package nn

import (
	"fmt"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// TokenLogProbs returns the per-token log-probabilities [seq] of the target ids
// under logits [seq, vocab] (§T464) — the differentiable bridge from a language
// model's logits to every preference/RL objective in this package (DPO/IPO/KTO/
// SimPO/CPO take sequence log-probs, GRPOLoss/PPOClipLoss take per-token ones).
// The CPU and BLAS backends stream the stable log-softmax gather for dense
// and padded rows with unit vocabulary stride.
// The composite fallback retains individual operations for explicit routing,
// unsupported backends, custom recorders and anomaly detection.
func TokenLogProbs(ctx *backend.Context, logits *tensor.Tensor, targets []int) (*tensor.Tensor, error) {
	if logits.Ndim() != 2 {
		return nil, fmt.Errorf("nn: TokenLogProbs needs logits [seq,vocab], got %v", logits.Shape())
	}
	seq, vocab := logits.Shape()[0], logits.Shape()[1]
	if len(targets) != seq {
		return nil, fmt.Errorf("nn: TokenLogProbs targets len %d != seq %d", len(targets), seq)
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	fused := seq > 0 && vocab > 1 && canFuseCPU(ctx, backend.OpTokenLogProbs, logits)
	// Copy the IDs because the tape needs them after the caller returns.
	// FP64 represents flat indices above the FP32 exact-integer limit.
	fidx := tensor.New(tensor.F64, tensor.Shape{seq})
	ids := fidx.Storage().F64()
	for i, t := range targets {
		if t < 0 || t >= vocab {
			return nil, fmt.Errorf("nn: TokenLogProbs target[%d]=%d out of vocab %d", i, t, vocab)
		}
		if fused {
			ids[i] = float64(t)
		} else {
			ids[i] = float64(i*vocab + t)
		}
	}
	if fused {
		return exec1(ctx, backend.OpTokenLogProbs, nil, logits, fidx)
	}
	ex := func(op backend.Op, attrs backend.Attrs, ins ...*tensor.Tensor) (*tensor.Tensor, error) {
		out, err := backend.Execute(ctx, op, ins, attrs)
		if err != nil {
			return nil, err
		}
		return out[0], nil
	}
	lastAxis := backend.ReduceAttrs{Axes: []int{1}, KeepDims: true}
	m, err := ex(backend.OpMax, lastAxis, logits)
	if err != nil {
		return nil, err
	}
	z, err := ex(backend.OpSub, nil, logits, m)
	if err != nil {
		return nil, err
	}
	e, err := ex(backend.OpExp, nil, z)
	if err != nil {
		return nil, err
	}
	s, err := ex(backend.OpSum, lastAxis, e)
	if err != nil {
		return nil, err
	}
	lse, err := ex(backend.OpLog, nil, s)
	if err != nil {
		return nil, err
	}
	// logp[i][target] = z[i][target] − lse[i]. Gather z[i][target] (a row copy of z_flat) then subtract
	// lse — bit-exact with the old one-hot·logp·sum (its sum added only the target term plus exact zeros),
	// but without the [seq,vocab] one-hot alloc or the logp/mul/sum full-vocab passes.
	zflat, err := ex(backend.OpReshape, backend.ReshapeAttrs{Shape: tensor.Shape{seq * vocab, 1}}, z)
	if err != nil {
		return nil, err
	}
	zt, err := ex(backend.OpEmbed, nil, zflat, fidx) // [seq,1] = z[i][targets[i]]
	if err != nil {
		return nil, err
	}
	diff, err := ex(backend.OpSub, nil, zt, lse) // [seq,1]
	if err != nil {
		return nil, err
	}
	return ex(backend.OpReshape, backend.ReshapeAttrs{Shape: tensor.Shape{seq}}, diff)
}

// SequenceLogProbs returns the summed log-probability (a scalar tensor) of the
// whole target sequence under logits [seq, vocab] — the per-response quantity the
// preference losses (DPO/IPO/KTO/SimPO/CPO) consume; run it once per response and
// assemble their [batch] inputs from the results.
func SequenceLogProbs(ctx *backend.Context, logits *tensor.Tensor, targets []int) (*tensor.Tensor, error) {
	lp, err := TokenLogProbs(ctx, logits, targets)
	if err != nil {
		return nil, err
	}
	//perfscan:ignore PS3038 SequenceLogProbs trivial wrapper, single OpSum, no loop
	out, err := backend.Execute(ctx, backend.OpSum, []*tensor.Tensor{lp}, backend.ReduceAttrs{})
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

func canFuseCPU(ctx *backend.Context, op backend.Op, logits *tensor.Tensor) bool {
	if !logits.IsContiguous() && (op != backend.OpTokenLogProbs || logits.Strides()[1] != 1 || logits.Strides()[0] < logits.Shape()[1]) {
		return false
	}
	return canFuseHost(ctx, op, logits.Dtype())
}

func canFuseHost(ctx *backend.Context, op backend.Op, dt tensor.Dtype) bool {
	if ctx.Backend == nil || ctx.HasOpBackendOverrides() {
		return false
	}
	if ctx.Recorder != nil {
		tape, ok := ctx.Recorder.(*autograd.Tape)
		if !ok || tape.AnomalyDetectionEnabled() {
			return false
		}
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		return false
	}
	// The registered BLAS provider delegates these operations and
	// their backward passes to CPU through ordinary backend dispatch.
	if ctx.Backend != cpu {
		blas, registered := backend.Get(backend.BLAS)
		if !registered || ctx.Backend != blas {
			return false
		}
	}
	_, ok = cpu.Kernel(op, dt)
	return ok
}
