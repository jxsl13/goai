package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/tensor"
)

// NewCache allocates an empty KV-cache for autoregressive decoding of this QuantMixtral
// (one post-RoPE K/V slot per block, filled as tokens are decoded). Reuses
// [MixtralCache] — the cache structure is identical to the float model's; only the
// projections differ. The sparse-MoE FFN is stateless (each token is routed afresh), so
// the cache concerns only the attention sublayer, exactly as in the float pipeline.
func (m *QuantMixtral) NewCache() *MixtralCache {
	return &MixtralCache{K: make([]*tensor.Tensor, len(m.Blocks)), V: make([]*tensor.Tensor, len(m.Blocks))}
}

// embedOne returns the f32 embedding row [1, dim] of a single token.
func (m *QuantMixtral) embedOne(token int) (*tensor.Tensor, error) {
	if token < 0 || token >= m.Config.Vocab {
		return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, m.Config.Vocab)
	}
	if m.mappedEmbedding != nil {
		return m.embedMappedRows([]int{token})
	}
	return embedRow(m.TokEmb, token, m.Config.Dim), nil
}

// DecodeStep advances the quantized Mixtral by one token at absolute position pos,
// appending its post-RoPE K/V to the cache and returning the next-token logits
// [1, vocab]. The attention mirrors [QuantLlama.DecodeStep] — quantized projections,
// RoPE at PosOffset=pos, the single query attending to the whole cache — and the FFN is
// the SPARSE top-k MoE ([QuantMoE.Forward] on one row): the router scores all E
// experts, but only the k it selects are evaluated, skipping (E−k)/E of the expert
// GEMVs — the dominant per-token cost of an MoE decode (4× fewer FFN weights touched
// for Mixtral's k=2 of E=8). Because Forward runs the identical sparse kernel sequence,
// a KV-cache decode matches the full Forward up to f32 reassociation. Inference-only.
func (m *QuantMixtral) DecodeStep(ctx *backend.Context, cache *MixtralCache, token, pos int) (*tensor.Tensor, error) {
	return m.decodeStep(ctx, cache, token, pos, true)
}

func (m *QuantMixtral) decodeStep(ctx *backend.Context, cache *MixtralCache, token, pos int, wantLogits bool) (*tensor.Tensor, error) {
	if pos < 0 || pos >= m.Config.Ctx {
		return nil, fmt.Errorf("nlp: position %d outside context %d", pos, m.Config.Ctx)
	}
	cfg := m.Config
	kv := cfg.kvHeads()
	x, err := m.embedOne(token)
	if err != nil {
		return nil, err
	}
	for l, b := range m.Blocks {
		xb, err := b.AttnNorm.Forward(ctx, x)
		if err != nil {
			return nil, err
		}
		q, err := b.Wq.Forward(ctx, xb)
		if err != nil {
			return nil, err
		}
		k, err := b.Wk.Forward(ctx, xb)
		if err != nil {
			return nil, err
		}
		v, err := b.Wv.Forward(ctx, xb)
		if err != nil {
			return nil, err
		}
		if q, k, v, err = b.applyAttentionExtras(ctx, q, k, v, cfg.Heads, kv); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6016,PS6017 RoPE attrs-literal dispatch, kernel-dominated | RoPE op dispatch, kernel dominates, no lever
		if q, err = exec1(ctx, backend.OpRoPE, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: cfg.Heads, PosOffset: pos}, q); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6016,PS6017 RoPE attrs-literal dispatch, kernel-dominated | RoPE op dispatch, kernel dominates, no lever
		if k, err = exec1(ctx, backend.OpRoPE, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: kv, PosOffset: pos}, k); err != nil {
			return nil, err
		}
		kNew, vNew := cache.bufs.appendKV(cache.K, cache.V, l, k, v)
		cache.K[l], cache.V[l] = kNew, vNew
		if !wantLogits && l == len(m.Blocks)-1 {
			return nil, nil
		}
		// single query at the last position attends to all cached keys → no causal mask
		//perfscan:ignore PS6016,PS6017 MHA attrs-literal dispatch, kernel-dominated | MHA op dispatch, kernel dominates, no lever
		a, err := exec1(ctx, backend.OpMHA, backend.AttnAttrs{Heads: cfg.Heads, KVHeads: kv, Causal: false}, q, kNew, vNew)
		if err != nil {
			return nil, err
		}
		o, err := b.Wo.Forward(ctx, a)
		if err != nil {
			return nil, err
		}
		if x, err = exec2(ctx, backend.OpAdd, nil, x, o); err != nil {
			return nil, err
		}
		// sparse-MoE FFN: only the top-k routed experts run for this token
		xf, err := b.FFNNorm.Forward(ctx, x)
		if err != nil {
			return nil, err
		}
		ff, err := b.MoE.Forward(ctx, xf)
		if err != nil {
			return nil, err
		}
		if x, err = exec2(ctx, backend.OpAdd, nil, x, ff); err != nil {
			return nil, err
		}
	}
	return m.logitsFromHidden(ctx, x)
}

// prefillLastLogits processes the full prompt and projects only its final row.
func (m *QuantMixtral) prefillLastLogits(ctx *backend.Context, cache *MixtralCache, prompt []int, maxNew int) (*tensor.Tensor, error) {
	var captureKV func(int, *tensor.Tensor, *tensor.Tensor)
	if cache != nil {
		rows := len(prompt)
		capacity := rows + min(maxNew-1, m.Config.Ctx-rows-1)
		captureKV = func(layer int, k, v *tensor.Tensor) {
			cache.K[layer], cache.V[layer] = cache.bufs.appendKVWithCapacity(cache.K, cache.V, layer, k, v, capacity)
		}
	}
	hidden, err := m.forwardHidden(ctx, prompt, captureKV)
	if err != nil {
		return nil, err
	}
	last, err := hidden.Slice(0, len(prompt)-1, len(prompt))
	if err != nil {
		return nil, err
	}
	return m.logitsFromHidden(ctx, last)
}

// Generate fills the KV cache from the prompt, then samples up to maxNew tokens
// with cached decoding. It returns the prompt and sampled tokens and stops at
// the context limit or an EOS token. [WithBackend] selects the backend for both
// phases.
func (m *QuantMixtral) Generate(prompt []int, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	gc := generation.Resolve(opts)
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	ctx := backend.NewContext()
	if gc.Backend != nil {
		ctx = ctx.WithBackend(gc.Backend)
	}
	pos := len(prompt)
	batched := pos > 1
	if ctx.Backend.Name() == backend.CPU {
		// Grouped prefill pays off once enough rows amortize its setup and
		// each expert is expected to see more than two tokens on average.
		batched = pos >= 32 && pos*m.Config.TopK > 2*m.Config.Experts
	}
	var cache *MixtralCache
	if !batched || maxNew > 1 && pos+1 < m.Config.Ctx {
		cache = m.NewCache()
	}
	out := append([]int(nil), prompt...)
	var logits *tensor.Tensor
	var err error
	if batched {
		logits, err = m.prefillLastLogits(ctx, cache, prompt, maxNew)
	} else {
		for i, token := range prompt {
			logits, err = m.decodeStep(ctx, cache, token, i, i == pos-1)
			if err != nil {
				break
			}
		}
	}
	if err != nil {
		return nil, err
	}
	for generated := range maxNew {
		if pos >= m.Config.Ctx {
			break
		}
		next := sampleToken(s, logits, out)
		out = append(out, next)
		if gc.Stop(next, s) {
			break
		}
		if generated+1 == maxNew || pos+1 == m.Config.Ctx {
			if next < 0 || next >= m.Config.Vocab {
				return nil, fmt.Errorf("nlp: token %d outside vocab %d", next, m.Config.Vocab)
			}
			break
		}
		l, err := m.DecodeStep(ctx, cache, next, pos)
		if err != nil {
			return nil, err
		}
		logits = l
		pos++
	}
	return out, nil
}
