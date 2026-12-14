package gpu

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/spark"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func newSparkMetal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	model, w, err := loadSparkMetalWeights(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	if limit < 0 || limit > w.Context || !compactKVHead(w.HeadDim) {
		return nil, fmt.Errorf("nlp/gpu: invalid Spark context %d or head width %d", limit, w.HeadDim)
	}
	if limit == 0 {
		limit = min(w.Context, 8192)
	}
	layout := sparkMetalLayoutFor(w)
	if layout.kvHeads > math.MaxInt32/w.HeadDim || limit > math.MaxInt32/layout.kvHeads/w.HeadDim {
		return nil, fmt.Errorf("nlp/gpu: Spark KV cache exceeds Metal indexing limits")
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	memory, err := sparkMemoryProfile(raw, w, layout)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	if _, err := memory.fitContext(limit, w.Context, 1, kvF16, budget, known, 0); err != nil {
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
	if err := setMetalKVStorage(&ops, dev, kvF16); err != nil {
		return nil, err
	}
	cfg := nlp.LlamaConfig{Vocab: w.Embedding.Shape[0], Dim: w.Dim, Heads: layout.heads, KVHeads: layout.kvHeads,
		Layers: len(w.Layers), Hidden: layout.hidden, Ctx: limit, Eps: w.Norm.Eps}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, w.HeadDim)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = kvF16, &w.Embedding, !layout.packed
	d.ffnGeGLUTanh = true
	m := &metalWindowDecoder{decoder: d, architecture: "Spark", attn: make([]metalWindowAttention, len(w.Layers))}
	mk := d.mkBuf(&err)
	makeKV := d.mkKVBuf(mk, &err)
	upload := d.loadMappedProjection(mapWeight, &err)
	bias := func(x *tensor.Tensor) buffer {
		if x == nil {
			return nil
		}
		return mk(flat1D(x)).b
	}
	var frequencies [2][]float64
	var inverses [2]buffer
	for i, l := range w.Layers {
		group := 0
		if l.Window != 0 {
			group = 1
		}
		if inverses[group] == nil && err == nil {
			inv := make([]float32, len(l.Frequencies))
			for j, f := range l.Frequencies {
				inv[j] = float32(f)
			}
			inverses[group], frequencies[group] = mk(inv).b, l.Frequencies
		} else if err == nil && !slices.Equal(frequencies[group], l.Frequencies) {
			err = fmt.Errorf("nlp/gpu: inconsistent Spark rotary profile in layer %d", i)
		}
		b := block{
			gAttn: mk(flat1D(l.AttentionNorm.Gamma)).b, gFFN: mk(flat1D(l.FFNNorm.Gamma)).b,
			wo: upload(l.Output), wG: upload(l.FFN[0]), wU: upload(l.FFN[1]), wD: upload(l.FFN[2]),
		}
		if l.PackedQKV != nil {
			b.wqkv, b.qkvBias = upload(l.PackedQKV), bias(l.PackedBias)
		} else {
			b.wq, b.wk, b.wv = upload(l.Query), upload(l.Key), upload(l.Value)
			b.qBias, b.kBias, b.vBias = bias(l.SeparateBias[0]), bias(l.SeparateBias[1]), bias(l.SeparateBias[2])
		}
		a := metalWindowAttention{gate: upload(l.Gate), heads: l.Heads, kvHeads: l.KVHeads,
			window: l.Window, inverse: inverses[group], rotary: 2 * len(l.Frequencies)}
		if err == nil {
			a.allocateCache(&b, limit, w.HeadDim, mk, makeKV)
		}
		m.attn[i] = a
		d.blocks = append(d.blocks, b)
	}
	d.gFinal, d.out = mk(flat1D(w.Norm.Gamma)), upload(w.Output)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	d.eager = &generation.EagerDecode{Vocab: cfg.Vocab, Context: limit, Step: m.step}
	return d, nil
}

type sparkMetalLayout struct {
	heads, kvHeads, hidden int
	fullKVHeads            int
	packed                 bool
	windowKV               []windowKVMemory
}

func sparkMetalLayoutFor(w spark.Weights) sparkMetalLayout {
	var layout sparkMetalLayout
	for _, layer := range w.Layers {
		layout.heads = max(layout.heads, layer.Heads)
		layout.kvHeads = max(layout.kvHeads, layer.KVHeads)
		layout.hidden = max(layout.hidden, layer.FFN[0].Out)
		layout.packed = layout.packed || layer.PackedQKV != nil
		if layer.Window == 0 {
			layout.fullKVHeads += layer.KVHeads
		} else {
			// Two ping-pong buffers for each of the Float32 K and V caches.
			layout.windowKV = append(layout.windowKV, windowKVMemory{maxTokens: metalWindowCacheLimit(layer.Window),
				bytesPerToken: 16 * int64(layer.KVHeads) * int64(w.HeadDim)})
		}
	}
	return layout
}

func loadSparkMetalWeights(raw *gguf.RawFileHandle) (nlp.QuantModel, spark.Weights, error) {
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, spark.Weights{}, err
	}
	source, ok := model.(interface{ SparkWeights() spark.Weights })
	if !ok {
		model.Close()
		return nil, spark.Weights{}, fmt.Errorf("nlp/gpu: invalid Spark text weights")
	}
	return model, source.SparkWeights(), nil
}

func sparkMemoryProfile(raw *gguf.RawFileHandle, w spark.Weights, layout sparkMetalLayout) (ModelMemory, error) {
	m := newMemoryProfile(raw, len(w.Layers))
	m.TrainedContext = w.Context
	m.windowKV = layout.windowKV
	attention := 1
	if layout.fullKVHeads == 0 {
		attention = 0
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(max(1, layout.fullKVHeads), w.HeadDim, attention, false)
	if err != nil || layout.heads < 1 || layout.heads > math.MaxInt32/w.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Spark memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(w.Dim, layout.heads*w.HeadDim, layout.kvHeads*w.HeadDim,
		layout.hidden, 0, 0, layout.packed, false)
	m.FixedScratch = m.ScratchPerRow + 4*(int64(w.Embedding.Shape[0])+int64(w.HeadDim))
	return m, nil
}
