package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// NewCache allocates an empty KV-cache for autoregressive decoding of this QuantLlama (one
// post-RoPE K/V slot per block, filled as tokens are decoded). Reuses LlamaCache — the cache
// structure is identical to the float model's; only the projections differ.
func (m *QuantLlama) NewCache() *LlamaCache {
	return &LlamaCache{K: make([]*tensor.Tensor, len(m.Blocks)), V: make([]*tensor.Tensor, len(m.Blocks))}
}

type quantDecodeAttention func(q, k, v *tensor.Tensor, attrs backend.AttnAttrs) (*tensor.Tensor, error)

type quantDecodeWorkspace struct {
	attention, feedForward nn.QuantProjectionWorkspace
	norm                   *tensor.Tensor
}

func (m *QuantLlama) newDecodeContext() *backend.Context {
	ctx := backend.NewContext()
	switch ctx.Backend.Name() {
	case backend.CPU, backend.Metal:
		// The host-resident engine handles the whole eager decode path,
		// including the single-row projections in K-quantized models.
		if len(m.Blocks) > 0 && m.Blocks[0].Wq != nil && groupedQKVQuant(m.Blocks[0].Wq.QT) {
			if b, ok := backend.Get(backend.CPUQ8K); ok {
				return ctx.WithBackend(b)
			}
		}
	}
	return ctx
}

func (m *QuantLlama) appendOnlyAttention(ctx *backend.Context) []quantDecodeAttention {
	var kernels []quantDecodeAttention
	var prepareInto func(tensor.Dtype) (backend.IntoKernel, bool)
	if canReuseQuantBuffers(ctx) {
		if p, ok := ctx.Backend.(interface {
			NewAppendOnlyAttentionInto(tensor.Dtype) (backend.IntoKernel, bool)
		}); ok {
			prepareInto = p.NewAppendOnlyAttentionInto
		}
	}
	var output *tensor.Tensor
	for i := range m.Blocks {
		var k quantDecodeAttention
		if prepareInto != nil {
			if into, ok := prepareInto(tensor.F32); ok {
				k = func(q, k, v *tensor.Tensor, attrs backend.AttnAttrs) (*tensor.Tensor, error) {
					if output == nil || !output.Shape().Equal(q.Shape()) {
						output = tensor.New(tensor.F32, q.Shape())
					}
					in, out := [3]*tensor.Tensor{q, k, v}, [1]*tensor.Tensor{output}
					if err := into(ctx, in[:], out[:], attrs); err != nil {
						return nil, err
					}
					return output, nil
				}
			}
		}
		if k == nil {
			k = ctx.NewAppendOnlyAttention(tensor.F32)
		}
		if k == nil {
			return nil
		}
		if kernels == nil {
			kernels = make([]quantDecodeAttention, len(m.Blocks))
		}
		kernels[i] = k
	}
	return kernels
}

// NewDecoder returns an eager token decoder owning one sequence. Positions
// start at zero and advance after a successful call. The model can be
// shared across independent decoders; call each decoder sequentially.
//
// With a BLAS attention route, each layer can retain float64, head-major
// copies of its float32 keys and values. This saves conversion during long
// decode and increases memory per stream. The arm64 SIMD CPU backend can
// retain an extra float32 key buffer for long, wide grouped-query streams.
// Backends without an append-only
// kernel and recording contexts use the ordinary attention path.
func (m *QuantLlama) NewDecoder(ctx *backend.Context) func(token int) (*tensor.Tensor, error) {
	if ctx == nil {
		ctx = m.newDecodeContext()
	} else {
		ctx = ctx.WithBackend(ctx.Backend)
	}
	cache := m.NewCache()
	kernels := m.appendOnlyAttention(ctx)
	pos := 0
	return func(token int) (*tensor.Tensor, error) {
		logits, err := m.decodeStep(ctx, cache, token, pos, kernels, nil)
		if err != nil {
			if cache.Len() > pos {
				if rollbackErr := cache.truncate(pos); rollbackErr != nil {
					return nil, fmt.Errorf("nlp: decode failed (%w), rollback: %w", err, rollbackErr)
				}
				kernels = m.appendOnlyAttention(ctx)
			}
			return nil, err
		}
		pos++
		return logits, nil
	}
}

// embedOne returns the f32 embedding row [1, dim] of a single token.
func (m *QuantLlama) embedOne(token int) (*tensor.Tensor, error) {
	if token < 0 || token >= m.Config.Vocab {
		return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, m.Config.Vocab)
	}
	if m.mappedEmbed != nil {
		return m.embedPrompt(nil, []int{token})
	}
	// typed row copy (embedRow) instead of a per-element AtF64/SetF64 loop over dim —
	// bit-identical bytes, ~20-40x on the embed. Matches the other decode models.
	return embedRow(m.TokEmb, token, m.Config.Dim), nil
}

func (m *QuantLlama) embedPrompt(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	if m.mappedEmbed != nil {
		x := tensor.New(tensor.F32, tensor.Shape{len(tokens), m.Config.Dim})
		if err := m.mappedEmbed.GatherRowsF32(x.Storage().F32(), tokens); err != nil {
			return nil, err
		}
		return x, nil
	}
	idx := tensor.New(m.TokEmb.Dtype(), tensor.Shape{len(tokens)})
	for i, token := range tokens {
		if token < 0 || token >= m.Config.Vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, m.Config.Vocab)
		}
		idx.SetF64(float64(token), i)
	}
	return exec1(ctx, backend.OpEmbed, nil, m.TokEmb, idx)
}

// DecodeStep advances the quantized model by one token at absolute position pos, appending its
// post-RoPE K/V to the cache and returning the next-token logits [1, vocab]. It mirrors
// Llama.DecodeStep (§T121) exactly — quantized projections, RoPE at PosOffset=pos, single-query
// attention over the whole cache — so a KV-cache decode of a quantized model matches its full
// Forward up to f32 reassociation on the selected backend.
func (m *QuantLlama) DecodeStep(ctx *backend.Context, cache *LlamaCache, token, pos int) (*tensor.Tensor, error) {
	return m.decodeStep(ctx, cache, token, pos, nil, nil)
}

func (m *QuantLlama) decodeStep(ctx *backend.Context, cache *LlamaCache, token, pos int, kernels []quantDecodeAttention, logitsWork *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
	if pos < 0 || pos >= m.Config.Ctx {
		return nil, fmt.Errorf("nlp: position %d outside context %d", pos, m.Config.Ctx)
	}
	x, err := m.embedOne(token)
	if err != nil {
		return nil, err
	}
	return m.decodeRows(ctx, cache, x, pos, kernels, logitsWork, false)
}

func (m *QuantLlama) decodeRows(ctx *backend.Context, cache *LlamaCache, x *tensor.Tensor, pos int, kernels []quantDecodeAttention, logitsWork *nn.QuantProjectionWorkspace, strictBatch bool) (*tensor.Tensor, error) {
	cfg := m.Config
	reuseBuffers := canReuseQuantBuffers(ctx)
	kv := cfg.kvHeads()
	// Granite scalars, matching QuantLlama.Forward (and Llama.DecodeStep); no-ops
	// for non-Granite models, so a KV-cached decode stays byte-identical there.
	x, err := scaleScalar(ctx, x, cfg.EmbeddingMult)
	if err != nil {
		return nil, err
	}
	var normScratch *tensor.Tensor
	var attentionWork, feedForwardWork *nn.QuantProjectionWorkspace
	if reuseBuffers {
		if cache.quantWork == nil {
			cache.quantWork = new(quantDecodeWorkspace)
		}
		attentionWork, feedForwardWork = &cache.quantWork.attention, &cache.quantWork.feedForward
		if cached := cache.quantWork.norm; cached == nil || cached.Dtype() != x.Dtype() || !cached.Shape().Equal(x.Shape()) {
			cache.quantWork.norm = newQuantNormScratch(x, true)
		}
		normScratch = cache.quantWork.norm
	}
	if strictBatch {
		logitsWork = nn.NewStrictBatchProjectionWorkspace()
		attentionWork, feedForwardWork = logitsWork, logitsWork
	}
	attn := backend.AttnAttrs{Heads: cfg.Heads, KVHeads: kv, Causal: false, Scale: cfg.attnScale()}
	for l, b := range m.Blocks {
		xb, err := m.normalize(ctx, b.AttnNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		q, k, v, err := quantAttentionProjections(ctx, b, xb, cfg.Heads, kv, attentionWork)
		if err != nil {
			return nil, err
		}
		// Qwen2 biases + Qwen3 QK-norm before RoPE, matching Forward (and Llama.DecodeStep);
		// nil fields are no-ops. Without this a KV-cached quantized decode of a Qwen model
		// would silently drop the extras and diverge from Forward.
		if q, k, v, err = prepareQuantQKV(ctx, b, q, k, v, cfg.Heads, kv); err != nil {
			return nil, err
		}
		q, k, err = finishQuantQK(ctx, b, q, k, cfg, pos, reuseBuffers)
		if err != nil {
			return nil, err
		}
		var a *tensor.Tensor
		if strictBatch {
			a, err = quantBatchAttention(ctx, cache, l, kernels, attn, q, k, v)
		} else {
			a, err = quantAppendAttention(ctx, cache, l, kernels, attn, q, k, v)
		}
		if err != nil {
			return nil, err
		}
		o, err := feedForwardWork.Project(ctx, b.Wo, a)
		if err != nil {
			return nil, err
		}
		if o, err = scaleScalar(ctx, o, cfg.ResidualMult); err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, o, reuseBuffers); err != nil {
			return nil, err
		}
		xf, err := m.normalize(ctx, b.FFNNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		ff, err := b.FFN.ForwardWithWorkspace(ctx, xf, feedForwardWork)
		if err != nil {
			return nil, err
		}
		if ff, err = scaleScalar(ctx, ff, cfg.ResidualMult); err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, ff, reuseBuffers); err != nil {
			return nil, err
		}
	}
	if x, err = m.normalize(ctx, m.Norm, x, normScratch); err != nil {
		return nil, err
	}
	logits, err := logitsWork.Project(ctx, m.Out, x)
	if err != nil {
		return nil, err
	}
	return divLogits(ctx, logits, cfg.LogitsScale)
}

// prefillLastLogits projects only the last hidden row in one causal pass.
// A non-nil cache retains the prompt's keys and values for subsequent steps.
func (m *QuantLlama) prefillLastLogits(ctx *backend.Context, cache *LlamaCache, tokens []int, maxNew int) (*tensor.Tensor, error) {
	if len(tokens) == 0 || len(tokens) > m.Config.Ctx {
		return nil, fmt.Errorf("nlp: prompt length %d outside (0,%d]", len(tokens), m.Config.Ctx)
	}
	x, err := m.embedPrompt(ctx, tokens)
	if err != nil {
		return nil, err
	}
	return m.prefillEmbeddings(ctx, cache, x, maxNew)
}

func (m *QuantLlama) prefillEmbeddings(ctx *backend.Context, cache *LlamaCache, x *tensor.Tensor, maxNew int) (*tensor.Tensor, error) {
	rows := x.Shape()[0]
	var captureKV func(int, *tensor.Tensor, *tensor.Tensor)
	if cache != nil {
		// The last sampled token needs no DecodeStep, so only its predecessors
		// can append rows. Bound the initial allocation by that count.
		capacity := rows + min(maxNew-1, m.Config.Ctx-rows-1)
		captureKV = func(layer int, k, v *tensor.Tensor) {
			cache.K[layer], cache.V[layer] = cache.bufs.appendKVWithCapacity(cache.K, cache.V, layer, k, v, capacity)
		}
	}
	hidden, err := m.hiddenFromEmbeddings(ctx, x, captureKV)
	if err != nil {
		return nil, err
	}
	last, err := hidden.Slice(0, rows-1, rows)
	if err != nil {
		return nil, err
	}
	return m.logitsFromHidden(ctx, last)
}

// Generate fills the KV cache from the prompt and samples up to maxNew tokens
// autoregressively. It returns the prompt followed by the sampled tokens and
// stops at the context limit. Use [Greedy] for deterministic argmax sampling.
//
// [WithEOS] also stops after including a stop token. [WithBackend] selects the backend
// for prompt processing and subsequent decode steps. The default eager route
// uses CPUQ8K for K-quantized models when available on a CPU or Apple Metal host.
// On supported CPUs, long prompts with plain greedy sampling can verify
// repeated continuations with a native batch of quantized projections.
func (m *QuantLlama) Generate(prompt []int, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	return m.generate(prompt, 0, nil, maxNew, s, opts)
}

// GenerateWithEmbeddings inserts causal float32 embedding rows between
// prefix and suffix. It returns only the generated IDs. The sampler sees
// text tokens in its history and the projected rows consume context.
func (m *QuantLlama) GenerateWithEmbeddings(prefix, suffix []int, embeddings *tensor.Tensor, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	if embeddings == nil || embeddings.Ndim() != 2 || embeddings.Dtype() != tensor.F32 || embeddings.Shape()[1] != m.Config.Dim || embeddings.Shape()[0] < 1 {
		return nil, fmt.Errorf("nlp: expected projected float32 rows of width %d", m.Config.Dim)
	}
	left := m.Config.Ctx - embeddings.Shape()[0]
	if len(prefix) > left || len(suffix) > left-len(prefix) {
		return nil, fmt.Errorf("nlp: projected prompt exceeds context")
	}
	if maxNew <= 0 || len(prefix)+len(suffix) == left {
		return nil, nil
	}
	prompt := append(append(make([]int, 0, len(prefix)+len(suffix)), prefix...), suffix...)
	if s == nil {
		s = Greedy()
	}
	out, err := m.generate(prompt, len(prefix), embeddings, maxNew, s, opts)
	if err != nil {
		return nil, err
	}
	return out[len(prompt):], nil
}

func (m *QuantLlama) generate(prompt []int, at int, embeddings *tensor.Tensor, maxNew int, s TokenSampler, opts []GenerateOption) ([]int, error) {
	gc := generation.Resolve(opts)
	var ctx *backend.Context
	if gc.Backend != nil {
		ctx = backend.NewContext().WithBackend(gc.Backend)
	} else {
		ctx = m.newDecodeContext()
	}
	pos := len(prompt)
	if embeddings != nil {
		pos += embeddings.Shape()[0]
	}
	var cache *LlamaCache
	var kernels []quantDecodeAttention
	if pos == 1 || maxNew > 1 && pos+1 < m.Config.Ctx {
		cache = m.NewCache()
		kernels = m.appendOnlyAttention(ctx)
	}
	out := append([]int(nil), prompt...)
	var logits *tensor.Tensor
	var err error
	// Generate consumes the tensor before the next projection. Samplers
	// that need a slice receive a copy from sampleToken.
	var logitsWork *nn.QuantProjectionWorkspace
	if maxNew > 1 && canReuseQuantBuffers(ctx) {
		logitsWork = new(nn.QuantProjectionWorkspace)
	}
	if embeddings != nil {
		width := m.Config.Dim
		x := tensor.New(tensor.F32, tensor.Shape{pos, width})
		data := x.Storage().F32()
		if len(prompt) > 0 {
			text, e := m.embedPrompt(ctx, prompt)
			if e != nil {
				return nil, e
			}
			text = text.Contiguous()
			words := text.Storage().F32()[text.Offset():][:len(prompt)*width]
			copy(data, words[:at*width])
			copy(data[(at+embeddings.Shape()[0])*width:], words[at*width:])
		}
		rows := embeddings.Contiguous()
		copy(data[at*width:], rows.Storage().F32()[rows.Offset():][:rows.Shape()[0]*width])
		logits, err = m.prefillEmbeddings(ctx, cache, x, maxNew)
	} else if pos == 1 {
		logits, err = m.decodeStep(ctx, cache, prompt[0], 0, kernels, logitsWork)
	} else {
		logits, err = m.prefillLastLogits(ctx, cache, prompt, maxNew)
	}
	if err != nil {
		return nil, err
	}
	lookup := embeddings == nil && !gc.DisableSpeculation && maxNew > quantDraftSize+1 && m.supportsQuantPromptLookup(ctx, s)
	shortPrompt := len(prompt) < shortQuantLookupPrompt
	retryAt := 0
	for generated := 0; generated < maxNew; generated++ {
		if pos >= m.Config.Ctx {
			break
		}
		next := sampleToken(s, logits, out)
		out = append(out, next)
		if gc.Stop(next, s) {
			break
		}
		if generated+1 == maxNew || pos+1 == m.Config.Ctx {
			// The next logit row would have no consumer. Keep the token
			// validation normally performed by DecodeStep.
			if next < 0 || next >= m.Config.Vocab {
				return nil, fmt.Errorf("nlp: token %d outside vocab %d", next, m.Config.Vocab)
			}
			break
		}
		if lookup && pos >= retryAt && maxNew-generated > quantDraftSize+1 && m.Config.Ctx-pos > quantDraftSize+1 {
			history := out
			if shortPrompt {
				history = out[len(prompt):]
			}
			draft := corroboratedQuantDraft(history, shortPrompt)
			if draft == nil && shortPrompt {
				draft = promptContinuationDraft(prompt, history)
			}
			if draft != nil {
				batch, accepted, verifyErr := m.verifyQuantDraft(ctx, cache, pos, kernels, next, draft)
				if verifyErr != nil || accepted < len(draft) {
					keep := pos + 1 + accepted
					if verifyErr != nil {
						keep = pos
					}
					if err := cache.truncate(keep); err != nil {
						return nil, err
					}
					kernels = m.appendOnlyAttention(ctx)
				}
				if verifyErr != nil || accepted < min(2, len(draft)) {
					retryAt = pos + accepted + 8
				}
				if verifyErr == nil {
					for _, token := range draft[:accepted] {
						out = append(out, token)
						if gc.Stop(token, s) {
							return out, nil
						}
					}
					logits = batch
					pos += 1 + accepted
					generated += accepted
					continue
				}
			}
		}

		l, err := m.decodeStep(ctx, cache, next, pos, kernels, logitsWork)
		if err != nil {
			return nil, err
		}
		logits = l
		pos++
	}
	return out, nil
}
