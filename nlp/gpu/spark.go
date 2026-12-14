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
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	source, ok := model.(interface{ SparkWeights() spark.Weights })
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: invalid Spark text weights")
	}
	w := source.SparkWeights()
	if limit < 0 || limit > w.Context || !compactKVHead(w.HeadDim) {
		return nil, fmt.Errorf("nlp/gpu: invalid Spark context %d or head width %d", limit, w.HeadDim)
	}
	if limit == 0 {
		limit = min(w.Context, 8192)
	}
	heads, kvHeads, hidden := 0, 0, 0
	packed := false
	for _, l := range w.Layers {
		heads, kvHeads, hidden = max(heads, l.Heads), max(kvHeads, l.KVHeads), max(hidden, l.FFN[0].Out)
		packed = packed || l.PackedQKV != nil
	}
	if kvHeads > math.MaxInt32/w.HeadDim || limit > math.MaxInt32/kvHeads/w.HeadDim {
		return nil, fmt.Errorf("nlp/gpu: Spark KV cache exceeds Metal indexing limits")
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
	if err := setMetalKVStorage(&ops, dev, kvF16); err != nil {
		return nil, err
	}
	cfg := nlp.LlamaConfig{Vocab: w.Embedding.Shape[0], Dim: w.Dim, Heads: heads, KVHeads: kvHeads,
		Layers: len(w.Layers), Hidden: hidden, Ctx: limit, Eps: w.Norm.Eps}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, w.HeadDim)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = kvF16, &w.Embedding, !packed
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
