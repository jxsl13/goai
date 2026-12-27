package gpu

import (
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/gemmatext"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

func newGemma3Metal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	return newGemma3Decoder(raw, limit, 1, metalBatchConfig{})
}

func newGemma3Decoder(raw *gguf.RawFileHandle, limit, slots int, pool metalBatchConfig) (*Decoder, error) {
	encoder := raw.Metadata["general.architecture"] == "gemma-embedding"
	model, c, err := loadGemma3MetalWeights(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	if limit < 0 || limit > c.Context {
		return nil, fmt.Errorf("nlp/gpu(metal): Gemma 3 context %d outside [0,%d]", limit, c.Context)
	}
	if limit == 0 {
		limit = min(c.Context, 8192)
	}
	first := c.Layers[0]
	if slots < 1 || first.KVHeads < 1 || first.HeadWidth < 1 || first.HeadWidth > math.MaxInt32/first.KVHeads {
		return nil, fmt.Errorf("nlp/gpu(metal): invalid Gemma 3 cache geometry")
	}
	kvWidth := first.HeadWidth * first.KVHeads
	if limit > math.MaxInt32/kvWidth/slots {
		return nil, fmt.Errorf("nlp/gpu(metal): Gemma 3 cache exceeds buffer limits")
	}

	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	configure := func(r recorder, err error) (recorder, error) {
		if err == nil {
			if encoder {
				if cache, ok := r.(interface{ UseRowWeightCache() }); ok {
					cache.UseRowWeightCache()
				}
			} else if precise, ok := r.(interface{ UseFloat32ShortProjections() }); ok {
				precise.UseFloat32ShortProjections()
			}
			if pool.weightCache != nil {
				if cache, ok := r.(interface{ SetBatchWeightCache(bool) }); ok {
					cache.SetBatchWeightCache(*pool.weightCache)
				}
			}
		}
		return r, err
	}
	poolRecorder := dev.NewDecodeRecorderPool()
	ops := metalOpsWithPool(dev, func(concurrent bool) (recorder, error) {
		return configure(poolRecorder(concurrent))
	})
	ops.newProfilingRecorder = func(maxEvents int, dst *backend.RecorderProfile) (recorder, error) {
		return configure(dev.NewDecodeProfilingRecorder(maxEvents, dst))
	}
	if !encoder && compactKVHead(first.HeadWidth) {
		if err := setMetalKVStorage(&ops, dev, kvF16); err != nil {
			return nil, err
		}
	} else if slots > 1 || pool.usesPagedKV() {
		return nil, fmt.Errorf("nlp/gpu(metal): batched Gemma 3 requires a binary16 KV head width")
	}
	var layout metalKVLayout
	kvTokens := limit * slots
	if pool.usesPagedKV() {
		paged, ok := dev.(interface{ PagedF16KVAvailable() bool })
		if !ok || !paged.PagedF16KVAvailable() {
			return nil, fmt.Errorf("nlp/gpu(metal): paged Gemma 3 requires tier-2 Metal argument buffers")
		}
		layout, err = pool.poolLayout(first.KVHeads, first.HeadWidth, len(c.Layers))
		if err != nil {
			return nil, err
		}
		kvTokens = layout.seed * metalKVPageTokens
	}
	memory, err := gemma3MemoryProfile(raw, c)
	if err != nil {
		return nil, err
	}
	if encoder {
		// The encoder needs full-sequence scratch but no persistent KV.
		memory.KVPerToken[ops.kvStorage] = 0
		if memory.ScratchPerRow > 0 && int64(limit-1) > (math.MaxInt64-memory.FixedScratch)/memory.ScratchPerRow {
			return nil, fmt.Errorf("nlp/gpu: EmbeddingGemma scratch exceeds addressable memory")
		}
		memory.FixedScratch += int64(limit-1) * memory.ScratchPerRow
	}
	budget, known := decoderMemoryBudget(dev)
	if _, err := memory.fitContext(limit, c.Context, slots, ops.kvStorage, budget, known, layout.reserved); err != nil {
		return nil, err
	}
	layout.useStorage(&ops, dev)
	mapWeight, err := mappedMetalWeights(dev, raw)
	if err != nil {
		return nil, err
	}
	cfg := nlp.LlamaConfig{Vocab: c.Embedding.Shape[0], Dim: c.Dim, Ctx: limit,
		Heads: first.Heads, KVHeads: first.KVHeads, Hidden: first.Gate.Out, Eps: float64(c.Epsilon)}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, first.HeadWidth)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = ops.kvStorage, c.Embedding, true
	d.metalKVLayout = layout
	d.scale, d.embMult = float32(first.AttentionScale), float32(math.Sqrt(float64(c.Dim)))
	d.ffnGeGLUTanh, d.sandwich, d.qkNorm = true, true, true
	d.gemma3Images = !encoder
	mk := d.mkBuf(&err)
	makeKV, makeValues := d.mkKVBuf(mk, &err), d.mkKVValueBuf(mk, &err)
	upload := func(q *nn.QuantLinear, float32Projection bool) linear {
		if err != nil {
			return nil
		}
		w, e := mapWeight(q)
		if errors.Is(e, backend.ErrQuantUnsupported) {
			w, e = ops.uploadQWeight(q.Weight, uint32(q.QT), q.Out, q.In)
		}
		if e != nil {
			err = e
			return nil
		}
		d.qweights = append(d.qweights, w)
		return quantLinear{w: w, float32Projection: float32Projection && !encoder}
	}
	var inverse [2]buffer
	for i, l := range c.Layers {
		mode := 0
		if l.Window > 0 {
			mode = 1
		}
		if inverse[mode] == nil && err == nil {
			inv := make([]float32, len(l.Frequencies))
			for j, f := range l.Frequencies {
				inv[j] = float32(f)
			}
			inverse[mode] = mk(inv).b
		}
		// Decoder attention uses float32 to match logits across prefill
		// and decode. The bidirectional encoder has no decode step.
		b := block{
			wq: upload(l.Query, true), wk: upload(l.Key, true), wv: upload(l.Value, true), wo: upload(l.AttentionOutput, true),
			wG: upload(l.Gate, false), wU: upload(l.Up, false), wD: upload(l.Down, false),
			gAttn: mk(l.AttentionNorm).b, gAttn2: mk(l.PostAttentionNorm).b,
			gFFN: mk(l.FFNNorm).b, gFFN2: mk(l.PostNorm).b,
			qN: mk(l.QueryNorm).b, kN: mk(l.KeyNorm).b, qNEps: c.Epsilon, kNEps: c.Epsilon,
			attentionWindow: l.Window, rotaryInverse: inverse[mode],
		}
		if !encoder {
			b.kC, b.vC = makeKV(kvTokens*d.kvDim), makeValues(kvTokens*d.kvDim)
		}
		if err != nil {
			d.Release()
			return nil, fmt.Errorf("nlp/gpu(metal): Gemma 3 layer %d: %w", i, err)
		}
		d.blocks = append(d.blocks, b)
	}
	d.gFinal = mk(c.FinalNorm)
	if !encoder {
		d.out = upload(c.Output, false)
		d.allocScratch(mk)
	}
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

func loadGemma3MetalWeights(raw *gguf.RawFileHandle) (io.Closer, gemmatext.DenseModel, error) {
	var model io.Closer
	var err error
	if raw.Metadata["general.architecture"] == "gemma-embedding" {
		model, err = nlp.QuantGemmaEmbeddingFromGGUF(raw)
	} else {
		model, err = nlp.QuantModelFromGGUF(raw)
	}
	if err != nil {
		return nil, gemmatext.DenseModel{}, err
	}
	source, ok := model.(interface {
		Gemma3Weights() (gemmatext.DenseModel, bool)
	})
	if !ok {
		model.Close()
		return nil, gemmatext.DenseModel{}, fmt.Errorf("nlp/gpu(metal): missing Gemma 3 dense weights")
	}
	c, ok := source.Gemma3Weights()
	if !ok || len(c.Layers) == 0 || c.LogitCap != 0 {
		model.Close()
		return nil, gemmatext.DenseModel{}, fmt.Errorf("nlp/gpu(metal): unsupported Gemma 3 output or layer geometry")
	}
	first := c.Layers[0]
	for _, layer := range c.Layers {
		if layer.Heads != first.Heads || layer.KVHeads != first.KVHeads ||
			layer.HeadWidth != first.HeadWidth || layer.AttentionScale != first.AttentionScale ||
			len(layer.Frequencies) != layer.HeadWidth/2 || layer.ResidualScale != 1 {
			model.Close()
			return nil, gemmatext.DenseModel{}, fmt.Errorf("nlp/gpu(metal): unsupported mixed Gemma 3 layer geometry")
		}
	}
	return model, c, nil
}

func gemma3MemoryProfile(raw *gguf.RawFileHandle, c gemmatext.DenseModel) (ModelMemory, error) {
	first := c.Layers[0]
	m := newMemoryProfile(raw, len(c.Layers))
	m.TrainedContext = c.Context
	var err error
	m.KVPerToken, err = memoryKVByStorage(first.KVHeads, first.HeadWidth, len(c.Layers), compactKVHead(first.HeadWidth))
	m.f32KV = !compactKVHead(first.HeadWidth)
	if err != nil || first.Heads < 1 || first.Heads > math.MaxInt32/first.HeadWidth {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Gemma 3 memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, first.Heads*first.HeadWidth, first.KVHeads*first.HeadWidth,
		first.Gate.Out, 0, 0, false, false)
	m.logitRowBytes = 4 * int64(c.Embedding.Shape[0])
	m.FixedScratch = m.ScratchPerRow + m.logitRowBytes + 4*int64(first.HeadWidth)
	return m, nil
}
