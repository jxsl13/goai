package nlp

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/lfm2"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type quantLFM2 struct{ model *lfm2.Model }

func loadQuantLFM2(raw *gguf.RawFileHandle) (*quantLFM2, error) {
	model, err := lfm2.Load(raw)
	if err != nil {
		return nil, err
	}
	return &quantLFM2{model}, nil
}

type lfm2Cache struct {
	attention  LlamaCache
	history    [][]float32
	position   int
	projection nn.QuantProjectionWorkspace
}

func (m *quantLFM2) newCache() *lfm2Cache {
	n := len(m.model.Layers)
	return &lfm2Cache{
		attention: LlamaCache{K: make([]*tensor.Tensor, n), V: make([]*tensor.Tensor, n)},
		history:   make([][]float32, n),
	}
}

// Forward computes all next-token logits for a causal LFM2 input.
func (m *quantLFM2) Forward(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	return m.forward(ctx, m.newCache(), tokens, false)
}

func (m *quantLFM2) forward(ctx *backend.Context, cache *lfm2Cache, tokens []int, lastOnly bool) (*tensor.Tensor, error) {
	c := m.model.Config
	if len(tokens) == 0 || len(tokens) > c.Context-cache.position {
		return nil, fmt.Errorf("nlp: LFM2 input exceeds its context of %d tokens", c.Context)
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	dim := c.Dim
	x := tensor.New(tensor.F32, tensor.Shape{len(tokens), dim})
	if err := m.model.Embedding.GatherRowsF32(x.Storage().F32(), tokens); err != nil {
		return nil, err
	}
	reuse := canReuseQuantBuffers(ctx)
	normScratch := newQuantNormScratch(x, reuse)
	projection := &cache.projection
	for i, layer := range m.model.Layers {
		in, err := quantRMSNorm(ctx, layer.OperatorNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		var update *tensor.Tensor
		if layer.Conv != nil {
			update, err = lfm2ShortConv(ctx, layer.Conv, in, &cache.history[i], c.Taps, projection)
		} else {
			update, err = lfm2Attention(ctx, c, layer.Attention, in, cache, i, projection)
		}
		if err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, update, reuse); err != nil {
			return nil, err
		}
		in, err = quantRMSNorm(ctx, layer.FFNNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		update, err = layer.FFN.ForwardWithWorkspace(ctx, in, projection)
		if err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, update, reuse); err != nil {
			return nil, err
		}
	}
	if lastOnly && len(tokens) > 1 {
		var err error
		x, err = x.Slice(0, len(tokens)-1, len(tokens))
		if err != nil {
			return nil, err
		}
	}
	x, err := m.model.Norm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	out, err := m.model.Output.Forward(ctx, x)
	if err == nil {
		cache.position += len(tokens)
	}
	return out, err
}

func lfm2ShortConv(ctx *backend.Context, conv *lfm2.ShortConv, input *tensor.Tensor, history *[]float32, taps int, work *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
	bcx, err := work.Project(ctx, conv.In, input)
	if err != nil {
		return nil, err
	}
	rows, dim := input.Shape()[0], input.Shape()[1]
	if *history == nil {
		*history = make([]float32, (taps-1)*dim)
	}
	filtered := tensor.New(tensor.F32, tensor.Shape{rows, dim})
	for row := range rows {
		bands := bcx.Storage().F32()[bcx.Offset()+row*3*dim:][:3*dim]
		out := filtered.Storage().F32()[row*dim:][:dim]
		for ch := range dim {
			kernel := conv.Filter[ch*taps:][:taps]
			var y float32
			for i := range taps - 1 {
				y += (*history)[i*dim+ch] * kernel[i]
			}
			y += (bands[ch] * bands[2*dim+ch]) * kernel[taps-1]
			out[ch] = bands[dim+ch] * y
		}
		copy(*history, (*history)[dim:])
		state := (*history)[(taps-2)*dim:]
		for ch := range dim {
			state[ch] = bands[ch] * bands[2*dim+ch]
		}
	}
	return work.Project(ctx, conv.Out, filtered)
}

func lfm2Attention(ctx *backend.Context, c lfm2.Config, a *lfm2.Attention, input *tensor.Tensor, cache *lfm2Cache, layer int, work *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
	block := QuantBlock{Wq: a.Q, Wk: a.K, Wv: a.V, QNorm: a.QNorm, KNorm: a.KNorm, Bq: a.QBias, Bk: a.KBias, Bv: a.VBias}
	q, k, v, err := quantAttentionProjections(ctx, &block, input, c.Heads, c.KVHeads, work)
	if err != nil {
		return nil, err
	}
	if q, k, v, err = applyQwenAttnExtras(ctx, &block, q, k, v, c.Heads, c.KVHeads); err != nil {
		return nil, err
	}
	cfg := LlamaConfig{Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads, RopeBase: c.RopeBase}
	if q, k, err = rotateQuantQK(ctx, q, k, cfg, cache.position, canReuseQuantBuffers(ctx)); err != nil {
		return nil, err
	}
	state := &cache.attention
	k, v = state.bufs.appendKV(state.K, state.V, layer, k, v)
	state.K[layer], state.V[layer] = k, v
	y, err := exec3(ctx, backend.OpMHA, backend.AttnAttrs{Heads: c.Heads, KVHeads: c.KVHeads, Causal: true, Window: c.Window}, q, k, v)
	if err != nil {
		return nil, err
	}
	return work.Project(ctx, a.Out, y)
}

func (m *quantLFM2) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	c := m.model.Config
	if len(prompt) == 0 || len(prompt) > c.Context {
		return nil, fmt.Errorf("nlp: LFM2 prompt length outside [1,%d]", c.Context)
	}
	for _, token := range prompt {
		if uint(token) >= uint(c.Vocab) {
			return nil, fmt.Errorf("nlp: LFM2 token %d outside vocabulary", token)
		}
	}
	out := slices.Clone(prompt)
	maxNew = min(maxNew, c.Context-len(prompt))
	if maxNew <= 0 {
		return out, nil
	}
	options := generation.Resolve(opts)
	ctx := backend.NewContext()
	if options.Backend != nil {
		ctx = ctx.WithBackend(options.Backend)
	}
	cache, input := m.newCache(), prompt
	for range maxNew {
		logits, err := m.forward(ctx, cache, input, true)
		if err != nil {
			return nil, err
		}
		next := sampleToken(sampler, logits, out)
		if uint(next) >= uint(c.Vocab) {
			return nil, fmt.Errorf("nlp: LFM2 sampled token %d outside vocabulary", next)
		}
		out = append(out, next)
		if options.Stop(next, sampler) {
			break
		}
		input = out[len(out)-1:]
	}
	return out, nil
}

func (m *quantLFM2) Close() error { return m.model.Close() }
