package gpu

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/gptoss"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func newGPTOSSMetal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	model, w, err := loadGPTOSSMetalWeights(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	if limit < 0 || limit > w.Context || !compactKVHead(w.HeadDim) {
		return nil, fmt.Errorf("nlp/gpu: invalid GPT-OSS context %d or head width %d", limit, w.HeadDim)
	}
	if limit == 0 {
		limit = w.Context
	}
	if limit > math.MaxInt32/(w.KVHeads*w.HeadDim) {
		return nil, fmt.Errorf("nlp/gpu: GPT-OSS KV cache exceeds Metal indexing limits")
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	memory, err := gptossMemoryProfile(raw, w)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	if _, err := memory.fitContext(limit, w.Context, 1, kvF16, budget, known, 0); err != nil {
		return nil, err
	}
	ops := newMetalDecoderOps(dev)
	ops.kvStorage, ops.newKVBuffer = kvF16, dev.NewDecodeF16KVBuffer
	if err := configureMappedMetalMoE(&ops, dev, raw); err != nil {
		return nil, err
	}
	if ops.mapQWeight, err = mappedMetalWeights(dev, raw); err != nil {
		return nil, err
	}
	ops.groupQWeights = dev.GroupDecodeWeights
	routers := make([]*tensor.Tensor, len(w.Layers))
	for i := range routers {
		name := fmt.Sprintf("blk.%d.ffn_gate_inp.weight", i)
		t, err := raw.Tensors[name].Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp/gpu: GPT-OSS router %d: %w", i, err)
		}
		router, err := t.Cast(tensor.F32).Transpose(0, 1)
		if err != nil {
			return nil, err
		}
		routers[i] = router.Contiguous()
	}
	vector := func(data []float32) *tensor.Tensor {
		return tensor.WrapFloat32(tensor.Shape{len(data)}, data)
	}
	norm := func(data []float32) *nn.RMSNorm {
		return &nn.RMSNorm{Gamma: vector(data), Eps: float64(w.Epsilon)}
	}
	cfg := nlp.LlamaConfig{Vocab: w.Embedding.Shape[0], Ctx: limit, Dim: w.Dim, Heads: w.Heads, KVHeads: w.KVHeads,
		Layers: len(w.Layers), Hidden: w.Layers[0].Hidden, Eps: float64(w.Epsilon)}
	d, err := newQuantizedTransformer(cfg, nil, norm(w.FinalNorm), w.Output, cfg.Layers, w.HeadDim, ops,
		func(i int) (nlp.QuantBlock, *nlp.QuantMoE) {
			l := w.Layers[i]
			return nlp.QuantBlock{
				AttnNorm: norm(l.AttentionNorm), FFNNorm: norm(l.FFNNorm),
				Wq: l.Query, Wk: l.Key, Wv: l.Value, Wo: l.Output,
				Bq: vector(l.QueryBias), Bk: vector(l.KeyBias), Bv: vector(l.ValueBias),
			}, &nlp.QuantMoE{Router: routers[i], Experts: l.Experts, TopK: w.TopK}
		})
	if err != nil {
		return nil, err
	}
	d.mappedEmbed = &w.Embedding
	d.profiledRotary, d.rotaryGain, d.routedScale = true, w.RotaryGain, w.ExpertScale
	for i, value := range w.Frequencies[0] {
		d.invHost[i] = float32(value)
	}
	if err := d.dinv.b.UploadF32(d.invHost); err != nil {
		d.Release()
		return nil, err
	}
	mk := d.mkBuf(&err)
	var localInverse buffer
	if !slices.Equal(w.Frequencies[0], w.Frequencies[1]) {
		values := make([]float32, len(w.Frequencies[1]))
		for i, value := range w.Frequencies[1] {
			values[i] = float32(value)
		}
		localInverse = mk(values).b
	}
	for i, layer := range w.Layers {
		b := &d.blocks[i]
		b.attentionSinks, b.attentionWindow = mk(layer.Sinks).b, layer.Window
		b.oBias, b.routerBias = mk(layer.OutputBias).b, mk(layer.RouterBias).b
		b.expertBias = [3]buffer{mk(layer.GateBias).b, mk(layer.UpBias).b, mk(layer.DownBias).b}
		if layer.Window != 0 {
			b.rotaryInverse = localInverse
		}
	}
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

func loadGPTOSSMetalWeights(raw *gguf.RawFileHandle) (nlp.QuantModel, gptoss.Weights, error) {
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, gptoss.Weights{}, err
	}
	source, ok := model.(interface{ GPTOSSWeights() gptoss.Weights })
	if !ok {
		model.Close()
		return nil, gptoss.Weights{}, fmt.Errorf("nlp/gpu: invalid GPT-OSS weights")
	}
	return model, source.GPTOSSWeights(), nil
}

func gptossMemoryProfile(raw *gguf.RawFileHandle, w gptoss.Weights) (ModelMemory, error) {
	m := newMemoryProfile(raw, len(w.Layers))
	m.TrainedContext = w.Context
	var err error
	// The current decoder retains complete KV buffers even in layers that
	// mask attention to a sliding window.
	m.KVPerToken, err = memoryKVByStorage(w.KVHeads, w.HeadDim, len(w.Layers), false)
	if err != nil || len(w.Layers) == 0 || w.Heads < 1 || w.Heads > math.MaxInt32/w.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid GPT-OSS memory geometry")
	}
	layer := w.Layers[0]
	m.ScratchPerRow = decoderScratchBytes(w.Dim, w.Heads*w.HeadDim, w.KVHeads*w.HeadDim,
		layer.Hidden, len(layer.Experts), 0, true, true)
	m.FixedScratch = m.ScratchPerRow + 4*(int64(w.Embedding.Shape[0])+int64(w.HeadDim))
	return m, nil
}
