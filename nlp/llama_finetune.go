package nlp

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// LlamaFineTuneBatch holds the residual after a frozen embedding and
// leading blocks for one token sequence. Reuse it across optimizer steps
// on the same sequence. PrepareFineTune retains one [tokens, dim] matrix.
// PrepareLoRA also retains the first adapted block’s frozen inputs and projections.
// Prepare it again after changing frozen weights, configuration or routing.
// Only update the tensors returned by Params, in place between calls.
type LlamaFineTuneBatch struct {
	model          *Llama
	config         LlamaConfig
	routing        []backend.Name
	ctx            *backend.Context
	residual       *tensor.Tensor
	frozen, blocks int
	params         []*tensor.Tensor
	trainable      []*tensor.Tensor
	qkv            *llamaFrozenQKV
}

// Params traverses these nested modules. Check them before inspecting
// parameter identity, including when a caller replaces a block.
func (m *Llama) fineTuneReady() bool {
	if m == nil || m.TokEmb == nil || m.Norm == nil || m.Out == nil {
		return false
	}
	for _, block := range m.Blocks {
		if block == nil || block.AttnNorm == nil || block.FFNNorm == nil || block.FFN == nil {
			return false
		}
	}
	return true
}

// PrepareFineTune computes the frozen embedding and first frozenBlocks
// transformer blocks without recording a graph. Use zero to freeze only
// the embedding or len(m.Blocks) to train just the final norm and output.
// The caller may reuse the token slice after this call. Each trainable
// parameter must have separate storage from every other parameter.
func (m *Llama) PrepareFineTune(ctx *backend.Context, tokens []int, frozenBlocks int) (*LlamaFineTuneBatch, error) {
	return m.prepareFineTune(ctx, tokens, frozenBlocks, nil)
}

func (m *Llama) prepareFineTune(ctx *backend.Context, tokens []int, frozenBlocks int, adapters []*tensor.Tensor) (*LlamaFineTuneBatch, error) {
	if !m.fineTuneReady() || frozenBlocks < 0 || frozenBlocks > len(m.Blocks) {
		return nil, fmt.Errorf("nlp: invalid Llama or frozen block count %d", frozenBlocks)
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	if ctx.Backend == nil {
		return nil, fmt.Errorf("nlp: Llama fine-tuning requires a backend")
	}
	if err := validateLayerBackends(m.LayerBackends, len(m.Blocks)); err != nil {
		return nil, err
	}
	params := appendLlamaBlockParams([]*tensor.Tensor{m.TokEmb}, m.Blocks[:frozenBlocks])
	start := len(params)
	params = appendLlamaBlockParams(params, m.Blocks[frozenBlocks:])
	params = append(params, m.Norm.Gamma, m.Out)
	trainable := params[start:]
	if adapters != nil {
		trainable = adapters
	}
	// Tied base storage is safe only when every use remains frozen.
	counts := make(map[*tensor.Storage]int, len(params))
	for i, p := range params {
		if p == nil {
			return nil, fmt.Errorf("nlp: nil Llama parameter %d", i)
		}
		counts[p.Storage()]++
	}
	for i, p := range trainable {
		if counts[p.Storage()] != 1 {
			return nil, fmt.Errorf("nlp: shared Llama fine-tuning parameter %d", i)
		}
		if p.Dtype() == tensor.F32 {
			for _, q := range params {
				if p != q && q.Dtype() == tensor.F32 && strided.OverlapF32(p.Storage().F32(), q.Storage().F32()) {
					return nil, fmt.Errorf("nlp: overlapping Llama fine-tuning parameter %d", i)
				}
			}
		}
	}
	ctx = ctx.WithRecorder(nil)
	x, err := m.Embed(ctx, tokens)
	if err != nil {
		return nil, err
	}
	x, err = scaleScalar(ctx, x, m.Config.EmbeddingMult)
	if err != nil {
		return nil, err
	}
	for layer := range frozenBlocks {
		x, err = m.forwardBlock(ctx, x, layer, nil)
		if err != nil {
			return nil, err
		}
	}
	return &LlamaFineTuneBatch{
		model: m, config: m.Config, routing: slices.Clone(m.LayerBackends),
		ctx: ctx, residual: x, frozen: frozenBlocks, blocks: len(m.Blocks),
		params: params, trainable: trainable,
	}, nil
}

// Params returns the trainable tensors in [Llama.Params] order.
// For [Llama.PrepareLoRA] only adapter matrices are included.
func (b *LlamaFineTuneBatch) Params() []*tensor.Tensor {
	return slices.Clone(b.trainable)
}

// LossAndGrad evaluates the trainable layers on the prepared sequence.
// Targets and loss options may vary each step. Gradients follow [LlamaFineTuneBatch.Params].
// The loss and seeding rules are the same as [Llama.LossAndGrad].
func (b *LlamaFineTuneBatch) LossAndGrad(targets *tensor.Tensor, opts ...nn.CEOption) (*tensor.Tensor, []*tensor.Tensor, error) {
	if b == nil || b.model == nil || targets == nil || targets.Ndim() != 1 || targets.Numel() != b.residual.Shape()[0] {
		return nil, nil, fmt.Errorf("nlp: need a prepared Llama batch and one target per token")
	}
	m := b.model
	if !m.fineTuneReady() || len(m.Blocks) != b.blocks || m.Config != b.config || !slices.Equal(m.LayerBackends, b.routing) || !slices.Equal(m.Params(), b.params) {
		return nil, nil, fmt.Errorf("nlp: Llama model changed since preparation")
	}
	var a backend.CrossEntropyAttrs
	for _, opt := range opts {
		opt(&a)
	}
	tape := autograd.NewTapeOn(b.ctx.Backend)
	rec := b.ctx.WithRecorder(tape)
	x := b.residual
	var err error
	saved := b.qkv
	for layer := b.frozen; layer < b.blocks; layer++ {
		var selected *tensor.Tensor
		if b.qkv != nil && layer == b.blocks-1 && a.HasIgnoreIndex && a.Reduction != backend.ReductionNone &&
			len(b.routing) == 0 && !b.ctx.HasOpBackendOverrides() && b.ctx.Backend.Name() == backend.CPU {
			// Native FP32 may regroup a weight gradient when the number
			// of rows changes. Keep its original contraction shape.
			exact, ok := b.ctx.Backend.(interface{ ExactF32ProjectionRows() bool })
			if x.Dtype() != tensor.F32 || ok && exact.ExactF32ProjectionRows() {
				targets, selected = llamaResponseRows(targets, a.IgnoreIndex)
			}
		}
		x, err = m.forwardBlockPrepared(rec, x, layer, nil, saved, selected)
		saved = nil
		if err != nil {
			return nil, nil, err
		}
	}
	// After the last attention block all remaining operations are
	// independent by row. For response-only readout tuning we can trim
	// the ignored prompt before even normalizing the frozen residual.
	if b.frozen == b.blocks && a.HasIgnoreIndex && a.Reduction != backend.ReductionNone &&
		len(m.LayerBackends) == 0 && !b.ctx.HasOpBackendOverrides() &&
		(m.Config.LogitsScale == 0 || m.Config.LogitsScale == 1) {
		first := 0
		for first < targets.Numel() && int(targets.AtF64(first)) == a.IgnoreIndex {
			first++
		}
		if first > 0 && first < targets.Numel() {
			x, err = x.Slice(0, first, targets.Numel())
			if err != nil {
				return nil, nil, err
			}
			targets, err = targets.Slice(0, first, targets.Numel())
			if err != nil {
				return nil, nil, err
			}
			// If all remaining labels are valid, the ordinary private
			// loss can overwrite the projection with its gradient.
			masked := false
			for i := range targets.Numel() {
				if int(targets.AtF64(i)) == a.IgnoreIndex {
					masked = true
					break
				}
			}
			// Keep the FP32 masked kernel's exact accumulation policy
			// even on builds that use approximate unmasked softmax.
			exact, ok := b.ctx.Backend.(interface{ ExactF32MeanLoss() bool })
			if !masked && (x.Dtype() != tensor.F32 || ok && exact.ExactF32MeanLoss()) {
				a.HasIgnoreIndex = false
				a.IgnoreIndex = 0
			}
		}
	}
	h, err := m.Norm.Forward(rec, x)
	if err != nil {
		return nil, nil, err
	}
	return m.finishLlamaLoss(b.ctx, tape, h, targets, b.trainable, a)
}
