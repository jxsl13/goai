package nlp

import (
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

const (
	quantDraftSize          = 3
	shortQuantLookupPrompt  = 256
	shortQuantLookupHistory = 128
)

func (m *QuantLlama) supportsQuantPromptLookup(ctx *backend.Context, sampler TokenSampler) bool {
	s, ok := sampler.(*Sampler)
	if !ok || s == nil || !(s.Temperature <= 0) || s.hasTokenPenalties() || !(s.DRYMultiplier <= 0) ||
		!canReuseQuantBuffers(ctx) {
		return false
	}
	p, ok := ctx.Backend.(interface{ SupportsResidentQuantGroupRows(int) bool })
	if !ok || !p.SupportsResidentQuantGroupRows(1+quantDraftSize) {
		return false
	}
	if _, ok := ctx.Backend.(interface {
		FuseSwiGLUStrictBatch(gate, up *tensor.Tensor) bool
	}); !ok {
		return false
	}
	if !packedQuantDraftProjection(m.Out) {
		return false
	}
	for _, block := range m.Blocks {
		for _, layer := range []*nn.QuantLinear{block.Wq, block.Wk, block.Wv, block.Wo, block.FFN.Gate, block.FFN.Up, block.FFN.Down} {
			if !packedQuantDraftProjection(layer) {
				return false
			}
		}
	}
	return true
}

func packedQuantDraftProjection(layer *nn.QuantLinear) bool {
	return layer != nil && groupedQKVQuant(layer.QT) &&
		layer.Out > 0 && layer.Out%4 == 0 && layer.In > 0 && layer.In%256 == 0
}

// corroboratedQuantDraft finds two earlier occurrences whose three following
// tokens agree. Short prompts have less room to amortize a rejected batch.
// For them the search uses only generated tokens and requires every match
// of the chosen suffix to have the same continuation.
func corroboratedQuantDraft(tokens []int, shortPrompt bool) []int {
	minSuffix := 2
	if shortPrompt {
		minSuffix = 1
		tokens = tokens[max(0, len(tokens)-shortQuantLookupHistory):]
	}
	for size := 4; size >= minSuffix; size-- {
		if len(tokens) <= size+quantDraftSize {
			continue
		}
		latest := len(tokens) - size
		suffix := tokens[latest:]
		var draft []int
		matches := 0
		for start := latest - quantDraftSize; start >= 0; start-- {
			end := start + size
			if !slices.Equal(tokens[start:end], suffix) {
				continue
			}
			following := tokens[end : end+quantDraftSize]
			if draft == nil {
				draft = following
			} else if !slices.Equal(draft, following) {
				if shortPrompt {
					matches = 0
					break
				}
				continue
			}
			matches++
			if matches == 2 && !shortPrompt {
				return draft
			}
		}
		if matches >= 2 {
			return draft
		}
	}
	return nil
}

// promptContinuationDraft copies from the prompt only when the longest
// matching suffix has a consistent continuation. Probe with one draft token
// at the minimum match length before attempting a full three-token draft.
func promptContinuationDraft(prompt, generated []int) []int {
	const minMatch = 7
	if len(generated) < minMatch {
		return nil
	}
	suffix := generated[len(generated)-minMatch:]
	best := minMatch - 1
	var draft []int
	for end := minMatch; end <= len(prompt)-quantDraftSize; end++ {
		if !slices.Equal(prompt[end-minMatch:end], suffix) {
			continue
		}
		matched := minMatch
		for matched < min(end, len(generated)) && prompt[end-matched-1] == generated[len(generated)-matched-1] {
			matched++
		}
		following := prompt[end : end+quantDraftSize]
		if matched > best {
			best, draft = matched, following
		} else if matched == best && !slices.Equal(draft, following) {
			draft = nil
		}
	}
	if draft != nil && best == minMatch {
		draft = draft[:1]
	}
	return draft
}

func (m *QuantLlama) verifyQuantDraft(ctx *backend.Context, cache *LlamaCache, pos int, kernels []quantDecodeAttention, next int, draft []int) (*tensor.Tensor, int, error) {
	var tokens [1 + quantDraftSize]int
	tokens[0] = next
	copy(tokens[1:], draft)
	x, err := m.embedPrompt(ctx, tokens[:1+len(draft)])
	if err != nil {
		return nil, 0, err
	}
	batch, err := m.decodeRows(ctx, cache, x, pos, kernels, nil, true)
	if err != nil {
		return nil, 0, err
	}

	rows := batch.Storage().F32()[batch.Offset():]
	vocab := batch.Shape()[1]
	accepted := 0
	for i, token := range draft {
		if sampling.Argmax(rows[i*vocab:][:vocab]) != token {
			break
		}
		accepted++
	}
	logits, err := batch.Slice(0, accepted, accepted+1)
	return logits, accepted, err
}

func quantAppendAttention(ctx *backend.Context, cache *LlamaCache, layer int, kernels []quantDecodeAttention, attrs backend.AttnAttrs, q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	key, value := cache.bufs.appendKV(cache.K, cache.V, layer, k, v)
	cache.K[layer], cache.V[layer] = key, value
	if kernels != nil {
		return kernels[layer](q, key, value, attrs)
	}
	return exec3(ctx, backend.OpMHA, attrs, q, key, value)
}

// quantBatchAttention uses the same singleton attention kernel and append
// order as ordinary decode. Only the weight projections are batched.
func quantBatchAttention(ctx *backend.Context, cache *LlamaCache, layer int, kernels []quantDecodeAttention, attrs backend.AttnAttrs, q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	out := tensor.New(tensor.F32, q.Shape())
	width := q.Shape()[1]
	for i := range q.Shape()[0] {
		query, err := q.Slice(0, i, i+1)
		if err != nil {
			return nil, err
		}
		key, err := k.Slice(0, i, i+1)
		if err != nil {
			return nil, err
		}
		value, err := v.Slice(0, i, i+1)
		if err != nil {
			return nil, err
		}
		row, err := quantAppendAttention(ctx, cache, layer, kernels, attrs, query, key, value)
		if err != nil {
			return nil, err
		}
		copy(out.Storage().F32()[i*width:][:width], row.Storage().F32()[row.Offset():][:width])
	}
	return out, nil
}
