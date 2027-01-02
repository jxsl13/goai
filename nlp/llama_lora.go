package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// ApplyLoRALlama attaches zero-initialized low-rank updates to the query,
// key, value and output projections from firstBlock through the final
// block. It returns their A and B matrices in block and projection order.
// Train only these parameters to keep the base frozen. Clear the blocks'
// LoRA fields to detach. Rebuild any decode caches after model changes.
func ApplyLoRALlama(m *Llama, firstBlock, r int, alpha float64, seed uint64) ([]*tensor.Tensor, error) {
	if !m.fineTuneReady() || firstBlock < 0 || firstBlock >= len(m.Blocks) || r <= 0 || alpha == 0 || math.IsNaN(alpha) || math.IsInf(alpha, 0) {
		return nil, fmt.Errorf("nlp: invalid Llama LoRA model, layer, rank or scale")
	}
	// Validate every layer before modifying the model, including narrower
	// K/V projections in grouped-query attention.
	for i, b := range m.Blocks {
		if b.LoRA != nil {
			return nil, fmt.Errorf("nlp: Llama block %d already has adapters", i)
		}
		if i < firstBlock {
			continue
		}
		for _, w := range []*tensor.Tensor{b.Wq, b.Wk, b.Wv, b.Wo} {
			if w == nil || w.Ndim() != 2 || w.Dtype() != m.TokEmb.Dtype() || r > min(w.Shape()[0], w.Shape()[1]) {
				return nil, fmt.Errorf("nlp: incompatible LoRA projection in block %d for rank %d", i, r)
			}
		}
	}
	var params []*tensor.Tensor
	for i := firstBlock; i < len(m.Blocks); i++ {
		b := m.Blocks[i]
		b.LoRA = make(map[string]*nn.LoRALinear, 4)
		for j, w := range []*tensor.Tensor{b.Wq, b.Wk, b.Wv, b.Wo} {
			l, err := nn.NewLoRA(w, r, alpha, seed+uint64(4*i+j))
			if err != nil {
				return nil, err
			}
			b.LoRA[llamaProjectionNames[j]] = l
			params = append(params, l.A, l.B)
		}
	}
	return params, nil
}

var llamaProjectionNames = [4]string{"q", "k", "v", "o"}

func (b *LlamaBlock) adapterParams(ps []*tensor.Tensor) []*tensor.Tensor {
	for _, key := range llamaProjectionNames {
		if l := b.LoRA[key]; l != nil {
			ps = append(ps, l.A, l.B)
		}
	}
	return ps
}

func (b *LlamaBlock) projection(ctx *backend.Context, x, w *tensor.Tensor, key string) (*tensor.Tensor, error) {
	if l := b.LoRA[key]; l != nil {
		if l.W != w {
			return nil, fmt.Errorf("nlp: changed Llama LoRA base %s", key)
		}
		return l.Forward(ctx, x)
	}
	return project(ctx, x, w)
}

// The first trainable block has constant normalized inputs. Cache only
// the base projections that do not depend on any adapter.
type llamaFrozenQKV struct {
	input *tensor.Tensor
	base  [3]*tensor.Tensor
}

func (p *llamaFrozenQKV) apply(ctx *backend.Context, b *LlamaBlock) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	result := p.base
	for i, w := range []*tensor.Tensor{b.Wq, b.Wk, b.Wv} {
		l := b.LoRA[llamaProjectionNames[i]]
		if l == nil {
			continue
		}
		if l.W != w {
			return nil, nil, nil, fmt.Errorf("nlp: changed Llama LoRA projection %d", i)
		}
		y, err := l.ForwardWithBase(ctx, p.input, result[i])
		if err != nil {
			return nil, nil, nil, err
		}
		result[i] = y
	}
	return result[0], result[1], result[2], nil
}

// PrepareLoRA prepares a fixed sequence for adapter-only updates. It
// freezes the original model and caches the residual, normalized input
// and three base projections at the first adapted attention layer.
// Rebuild the batch if any frozen weight, input or configuration changes.
func (m *Llama) PrepareLoRA(ctx *backend.Context, tokens []int) (*LlamaFineTuneBatch, error) {
	if !m.fineTuneReady() {
		return nil, fmt.Errorf("nlp: need an initialized Llama model")
	}
	first := len(m.Blocks)
	var adapters []*tensor.Tensor
	for i, b := range m.Blocks {
		adapters = b.adapterParams(adapters)
		if len(adapters) > 0 && first == len(m.Blocks) {
			first = i
		}
	}
	if first == len(m.Blocks) {
		return nil, fmt.Errorf("nlp: no Llama attention adapters")
	}
	batch, err := m.prepareFineTune(ctx, tokens, first, adapters)
	if err != nil {
		return nil, err
	}
	layer := m.Blocks[first]
	layerCtx := contextForLayer(batch.ctx, m.LayerBackends, first)
	x, err := layer.AttnNorm.Forward(layerCtx, batch.residual)
	if err != nil {
		return nil, err
	}
	q, k, v, err := layer.baseQKV(layerCtx, x)
	if err != nil {
		return nil, err
	}
	batch.qkv = &llamaFrozenQKV{input: x, base: [3]*tensor.Tensor{q, k, v}}
	return batch, nil
}

// Gather positions in token order so embedding backward restores the full
// attention cotangent. Leave all-ignored batches to the ordinary loss.
func llamaResponseRows(labels *tensor.Tensor, ignore int) (*tensor.Tensor, *tensor.Tensor) {
	kept := 0
	for i := range labels.Numel() {
		if int(labels.AtF64(i)) != ignore {
			kept++
		}
	}
	if kept == 0 || kept == labels.Numel() {
		return labels, nil
	}
	selected := tensor.New(tensor.F64, tensor.Shape{kept})
	targets := tensor.New(labels.Dtype(), selected.Shape())
	j := 0
	for i := range labels.Numel() {
		id := labels.AtF64(i)
		if int(id) != ignore {
			selected.SetF64(float64(i), j)
			targets.SetF64(id, j)
			j++
		}
	}
	return targets, selected
}

// Merge into the fresh [out,in] conversion buffer before rotary
// permutation or quantization. The original weights remain frozen.
func (b *LlamaBlock) exportAttention(w *tensor.Tensor, key string) *tensor.Tensor {
	merged := transpose2D(w)
	adapter := b.LoRA[key]
	if adapter == nil {
		return merged
	}
	in, out := w.Shape()[0], w.Shape()[1]
	rank := adapter.R
	a := transpose2D(adapter.A).Storage().F64()
	factors := transpose2D(adapter.B).Storage().F64()
	scale := backend.AXPYAttrs{Alpha: adapter.Alpha / float64(rank)}.WithDefaults().Alpha
	dst := merged.Storage().F64()
	parallelChunks(out, in*out, func(lo, hi int) {
		row := make([]float64, in)
		for j := lo; j < hi; j++ {
			clear(row)
			for r, v := range factors[j*rank:][:rank] {
				for i, x := range a[r*in:][:in] {
					row[i] += x * v
				}
			}
			weight := dst[j*in:][:in]
			for i, x := range row {
				weight[i] += scale * x
			}
		}
	})
	return merged
}
