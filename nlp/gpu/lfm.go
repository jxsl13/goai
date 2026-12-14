package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/lfm"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

type gatedShortConvRecorder interface {
	GatedShortConvolution(projected, filter, history, next, out buffer, width, rows, taps int, reset bool) error
}

type metalLFMConv struct {
	in      linear
	filter  buffer
	history [2]buffer
}

func newLFMMetal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	model, err := lfm.Load(raw)
	if err != nil {
		return nil, err
	}
	c := model.Config
	if limit < 0 || limit > c.Context {
		return nil, fmt.Errorf("nlp/gpu: Liquid context limit %d outside [0,%d]", limit, c.Context)
	}
	if limit == 0 {
		limit = min(c.Context, 8192)
	}
	if limit > math.MaxInt32/(c.KVHeads*c.HeadDim) || c.Taps > math.MaxInt32/c.Dim {
		return nil, fmt.Errorf("nlp/gpu: Liquid cache geometry exceeds Metal buffer limits")
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	mapWeight, err := mappedMetalWeights(dev, raw)
	if err != nil {
		return nil, err
	}
	pool := dev.NewDecodeRecorderPool()
	ops := metalOpsWithPool(dev, func(concurrent bool) (recorder, error) {
		return uncachedMetalRecorder(pool(concurrent))
	})
	storage := kvF32
	if compactKVHead(c.HeadDim) {
		storage = kvF16
	}
	memory, err := liquidMemoryProfile(raw, model)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	if _, err := memory.fitContext(limit, c.Context, 1, storage, budget, known, 0); err != nil {
		return nil, err
	}
	if err := setMetalKVStorage(&ops, dev, storage); err != nil {
		return nil, err
	}
	cfg := nlp.LlamaConfig{Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads, Hidden: c.Hidden, Ctx: limit,
		Vocab: c.Vocab, Eps: c.Eps, RopeBase: c.RopeBase}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, c.HeadDim)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = storage, &model.Embedding, true
	if c.Experts > 0 {
		if err := configureMappedMetalMoE(&d.ops, dev, raw); err != nil {
			return nil, err
		}
		d.moe, d.residentMoE = true, true
		d.nExperts, d.topK = c.Experts, c.TopK
		d.moeSigmoid, d.routedScale = c.ExpertGating == 2, float32(c.ExpertScale)
	}
	m := &metalWindowDecoder{decoder: d, architecture: "Liquid", conv: make([]metalLFMConv, len(model.Layers)), attn: make([]metalWindowAttention, len(model.Layers)), taps: c.Taps}
	mk := d.mkBuf(&err)
	makeKV := d.mkKVBuf(mk, &err)
	upload := d.loadMappedProjection(mapWeight, &err)
	bias := func(x *tensor.Tensor) buffer {
		if x == nil {
			return nil
		}
		return mk(flat1D(x)).b
	}
	d.blocks = make([]block, len(model.Layers))
	for i, layer := range model.Layers {
		b := &d.blocks[i]
		b.gAttn, b.gFFN = mk(flat1D(layer.OperatorNorm.Gamma)).b, mk(flat1D(layer.FFNNorm.Gamma)).b
		if layer.PostOperatorNorm != nil {
			b.gAttn2, b.gFFN2 = mk(flat1D(layer.PostOperatorNorm.Gamma)).b, mk(flat1D(layer.PostFFNNorm.Gamma)).b
		}
		if layer.FFN != nil {
			b.wG, b.wU, b.wD = upload(layer.FFN.Gate), upload(layer.FFN.Up), upload(layer.FFN.Down)
		} else if err == nil {
			bank, uploadErr := d.ops.uploadMoEExperts(i, nil, c.Dim, c.ExpertHidden, 0, 0)
			if uploadErr != nil {
				d.Release()
				return nil, uploadErr
			}
			d.qweights = append(d.qweights, bank)
			b.moeBank, b.moeRouter = bank, d.f32Lin(mk)(layer.ExpertRouter)
			b.moeSelectionBias = mk(layer.ExpertBias).b
		}
		if a := layer.Attention; a != nil {
			b.wq, b.wk, b.wv, b.wo = upload(a.Q), upload(a.K), upload(a.V), upload(a.Out)
			b.qN, b.kN = mk(flat1D(a.QNorm.Gamma)).b, mk(flat1D(a.KNorm.Gamma)).b
			b.qBias, b.kBias, b.vBias = bias(a.QBias), bias(a.KBias), bias(a.VBias)
			b.qNEps, b.kNEps = float32(a.QNorm.Eps), float32(a.KNorm.Eps)
			m.attn[i] = metalWindowAttention{window: a.Window, heads: c.Heads, kvHeads: c.KVHeads, rotary: c.HeadDim}
			m.attn[i].allocateCache(b, limit, d.dk, mk, makeKV)
			if a.Gate != nil {
				m.attn[i].gate = upload(a.Gate)
			}
		} else {
			conv := layer.Conv
			b.wo = upload(conv.Out)
			m.conv[i] = metalLFMConv{
				in: upload(conv.In), filter: mk(conv.Filter).b,
				history: [2]buffer{mk(make([]float32, c.Dim*(c.Taps-1))).b, mk(make([]float32, c.Dim*(c.Taps-1))).b},
			}
		}
	}
	d.gFinal = mk(flat1D(model.Norm.Gamma))
	d.out = upload(model.Output)
	if len(c.RopeFactors) > 0 {
		for i, freq := range c.RotaryFrequencies(false) {
			d.invHost[i] = float32(freq)
		}
	}
	if c.LocalRopeBase > 0 {
		inv := make([]float32, c.HeadDim/2)
		for i, freq := range c.RotaryFrequencies(true) {
			inv[i] = float32(freq)
		}
		localInv := mk(inv).b
		for i := range m.attn {
			if m.attn[i].window > 0 {
				m.attn[i].inverse = localInv
			}
		}
	}
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	d.eager = &generation.EagerDecode{Vocab: c.Vocab, Context: limit, Step: m.step, Close: func() error {
		m.bcx.release()
		return nil
	}}
	return d, nil
}

func liquidMemoryProfile(raw *gguf.RawFileHandle, model *lfm.Model) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(model.Layers))
	m.TrainedContext = c.Context
	var fullAttention int
	for _, layer := range model.Layers {
		if a := layer.Attention; a != nil {
			if a.Window == 0 {
				fullAttention++
			} else {
				m.windowKV = append(m.windowKV, windowKVMemory{maxTokens: metalWindowCacheLimit(a.Window),
					bytesPerToken: 16 * int64(c.KVHeads) * int64(c.HeadDim)})
			}
		} else {
			// Two history buffers alternate when the gated convolution advances.
			m.StatePerStream += 8 * int64(c.Dim) * int64(c.Taps-1)
		}
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(c.KVHeads, c.HeadDim, fullAttention, false)
	m.f32KV = !compactKVHead(c.HeadDim)
	m.f32KV = !compactKVHead(c.HeadDim)
	if err != nil || c.Heads < 1 || c.Heads > math.MaxInt32/c.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Liquid memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, c.Heads*c.HeadDim, c.KVHeads*c.HeadDim,
		c.Hidden, c.Experts, 0, false, false)
	m.FixedScratch = m.ScratchPerRow + 4*(int64(c.Vocab)+int64(c.HeadDim))
	return m, nil
}
