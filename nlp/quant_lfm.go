package nlp

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/lfm"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type quantLFM struct {
	model   *lfm.Model
	experts []*QuantMoE
}

func loadQuantLFM(raw *gguf.RawFileHandle) (*quantLFM, error) {
	model, err := lfm.Load(raw)
	if err != nil {
		return nil, err
	}
	m := &quantLFM{model: model}
	c := model.Config
	if c.Experts != 0 {
		m.experts = make([]*QuantMoE, len(model.Layers))
		for i := c.DenseLayers; i < len(model.Layers); i++ {
			layer := model.Layers[i]
			prefix := fmt.Sprintf("blk.%d.", i)
			var banks [3]gguf.QuantTensor
			for j, name := range expertWeightNames {
				banks[j] = raw.Tensors[prefix+name]
			}
			experts, err := loadFusedExperts(prefix, banks, c.Dim, c.ExpertHidden, true)
			if err != nil {
				_ = m.Close()
				return nil, err
			}
			m.experts[i] = &QuantMoE{
				Router: layer.ExpertRouter, Experts: experts, TopK: c.TopK,
				selectionBias: layer.ExpertBias, sigmoidGate: c.ExpertGating == 2, selectionWeightScale: c.ExpertScale,
			}
		}
	}
	return m, nil
}

type lfmCache struct {
	attention                     LlamaCache
	frequencies, localFrequencies []float64
	rotary                        rotaryPhase
	history                       [][]float32
	position                      int
	projection                    nn.QuantProjectionWorkspace
}

func (m *quantLFM) newCache() *lfmCache {
	n := len(m.model.Layers)
	return &lfmCache{
		attention:        LlamaCache{K: make([]*tensor.Tensor, n), V: make([]*tensor.Tensor, n)},
		history:          make([][]float32, n),
		frequencies:      m.model.Config.RotaryFrequencies(false),
		localFrequencies: m.model.Config.RotaryFrequencies(true),
	}
}

// Forward computes all next-token logits for a causal Liquid input.
func (m *quantLFM) Forward(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	return m.forward(ctx, m.newCache(), tokens, false)
}

func (m *quantLFM) forward(ctx *backend.Context, cache *lfmCache, tokens []int, lastOnly bool) (*tensor.Tensor, error) {
	c := m.model.Config
	if len(tokens) == 0 || len(tokens) > c.Context-cache.position {
		return nil, fmt.Errorf("nlp: Liquid input exceeds its context of %d tokens", c.Context)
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
			update, err = lfmShortConv(ctx, layer.Conv, in, &cache.history[i], c.Taps, projection)
		} else {
			update, err = lfmAttention(ctx, c, layer.Attention, in, cache, i, projection)
		}
		if err != nil {
			return nil, err
		}
		if layer.PostOperatorNorm != nil {
			if update, err = quantRMSNorm(ctx, layer.PostOperatorNorm, update, normScratch); err != nil {
				return nil, err
			}
		}
		if x, err = addQuantResidual(ctx, x, update, reuse); err != nil {
			return nil, err
		}
		in, err = quantRMSNorm(ctx, layer.FFNNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		if layer.FFN != nil {
			update, err = layer.FFN.ForwardWithWorkspace(ctx, in, projection)
		} else {
			update, err = m.experts[i].Forward(ctx, in)
		}
		if err != nil {
			return nil, err
		}
		if layer.PostFFNNorm != nil {
			if update, err = quantRMSNorm(ctx, layer.PostFFNNorm, update, normScratch); err != nil {
				return nil, err
			}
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

func lfmShortConv(ctx *backend.Context, conv *lfm.ShortConv, input *tensor.Tensor, history *[]float32, taps int, work *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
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

func lfmAttention(ctx *backend.Context, c lfm.Config, a *lfm.Attention, input *tensor.Tensor, cache *lfmCache, layer int, work *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
	block := QuantBlock{Wq: a.Q, Wk: a.K, Wv: a.V, QNorm: a.QNorm, KNorm: a.KNorm, Bq: a.QBias, Bk: a.KBias, Bv: a.VBias}
	q, k, v, err := quantAttentionProjections(ctx, &block, input, c.Heads, c.KVHeads, work)
	if err != nil {
		return nil, err
	}
	if q, k, v, err = applyQwenAttnExtras(ctx, &block, q, k, v, c.Heads, c.KVHeads); err != nil {
		return nil, err
	}
	local := a.Window > 0 && c.LocalRopeBase > 0
	if local || len(c.RopeFactors) > 0 {
		frequencies := cache.frequencies
		if local {
			frequencies = cache.localFrequencies
		}
		q, k = q.Contiguous(), k.Contiguous()
		lfmApplyRotary(q, k, c.HeadDim, frequencies, cache)
	} else {
		cfg := LlamaConfig{Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads, RopeBase: c.RopeBase}
		if q, k, err = rotateQuantQK(ctx, q, k, cfg, cache.position, canReuseQuantBuffers(ctx)); err != nil {
			return nil, err
		}
	}
	state := &cache.attention
	k, v = state.bufs.appendKV(state.K, state.V, layer, k, v)
	state.K[layer], state.V[layer] = k, v
	y, err := exec3(ctx, backend.OpMHA, backend.AttnAttrs{Heads: c.Heads, KVHeads: c.KVHeads, Causal: true, Window: a.Window}, q, k, v)
	if err != nil {
		return nil, err
	}
	if a.Gate != nil {
		logits, err := work.Project(ctx, a.Gate, input)
		if err != nil {
			return nil, err
		}
		y = y.Contiguous()
		values := y.Storage().F32()[y.Offset():]
		gates := logits.Storage().F32()[logits.Offset():][:input.Shape()[0]*c.Heads]
		for head, logit := range gates {
			factor := float32(1 / (1 + math.Exp(-float64(logit))))
			features := values[head*c.HeadDim:][:c.HeadDim]
			for i := range features {
				features[i] *= factor
			}
		}
	}
	return work.Project(ctx, a.Out, y)
}

func lfmApplyRotary(q, k *tensor.Tensor, width int, frequencies []float64, cache *lfmCache) {
	qWidth, kWidth := q.Shape()[1], k.Shape()[1]
	qValues := q.Storage().F32()[q.Offset():]
	kValues := k.Storage().F32()[k.Offset():]
	for row := range q.Shape()[0] {
		cache.rotary.set(frequencies, cache.position+row)
		for _, features := range [][]float32{qValues[row*qWidth:][:qWidth], kValues[row*kWidth:][:kWidth]} {
			for head := 0; head < len(features); head += width {
				cache.rotary.rotateHead(features[head:][:width])
			}
		}
	}
}

func (m *quantLFM) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	c := m.model.Config
	if len(prompt) == 0 || len(prompt) > c.Context {
		return nil, fmt.Errorf("nlp: Liquid prompt length outside [1,%d]", c.Context)
	}
	for _, token := range prompt {
		if uint(token) >= uint(c.Vocab) {
			return nil, fmt.Errorf("nlp: Liquid token %d outside vocabulary", token)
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
			return nil, fmt.Errorf("nlp: Liquid sampled token %d outside vocabulary", next)
		}
		out = append(out, next)
		if options.Stop(next, sampler) {
			break
		}
		input = out[len(out)-1:]
	}
	return out, nil
}

func (m *quantLFM) Close() error {
	err := m.model.Close()
	for _, experts := range m.experts {
		if experts != nil {
			err = errors.Join(err, experts.Close())
		}
	}
	return err
}
