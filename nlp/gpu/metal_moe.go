package gpu

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// NewQuantMixtralMetal uploads a quantized Mixtral to Metal. The router and
// selected experts run in the same recorded graph as attention. Q4_K and Q6_K
// expert banks require 256-aligned dimensions and matching gate/up formats
// within each layer. Head widths 64, 96, 128, and 256 use a binary16 KV cache.
func NewQuantMixtralMetal(m *nlp.QuantMixtral) (*Decoder, error) {
	return newQuantMoEMetal(m, nil)
}

// NewQuantMixtralMetalFromGGUF serves a quantized Mixtral directly from a raw
// GGUF handle. Metal shares complete mapped expert pages and copies banks
// whose file pages are incomplete. Keep raw open until Decoder.Release.
// A context limit of zero uses the model's declared context size.
func NewQuantMixtralMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	model, err := nlp.QuantMixtralFromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	return newMappedQuantMoEMetal(model, raw, contextLimit)
}

// NewQuantQwen3MoEMetalFromGGUF serves Qwen3-MoE with GPU routing, mapped
// Q4_K or Q6_K expert banks, and a binary16 KV cache for supported head widths.
// Keep raw open until Decoder.Release. A context limit of zero
// uses the checkpoint's declared context size.
func NewQuantQwen3MoEMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	model, err := nlp.QuantQwen3MoEFromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	return newMappedQuantMoEMetal(model, raw, contextLimit)
}

func newMappedQuantMoEMetal(model *nlp.QuantMixtral, raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	defer model.Close()
	if contextLimit < 0 || contextLimit > model.Config.Ctx {
		return nil, fmt.Errorf("nlp/gpu: MoE cache limit %d outside [0,%d]", contextLimit, model.Config.Ctx)
	}
	if contextLimit > 0 {
		model.Config.Ctx = contextLimit
	}
	return newQuantMoEMetal(model, raw)
}

func newQuantMoEMetal(m *nlp.QuantMixtral, raw *gguf.RawFileHandle) (*Decoder, error) {
	if m == nil || len(m.Blocks) == 0 || m.Config.Heads <= 0 {
		return nil, fmt.Errorf("nlp/gpu: invalid quantized MoE")
	}
	first := m.Blocks[0]
	if first == nil || first.Wq == nil || first.Wq.Out < m.Config.Heads || first.Wq.Out%m.Config.Heads != 0 {
		return nil, fmt.Errorf("nlp/gpu: invalid quantized MoE query width")
	}
	headDim := first.Wq.Out / m.Config.Heads
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	cfg := m.Config
	lc := nlp.LlamaConfig{Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads,
		KVHeads: cfg.KVHeads, Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase}
	ops := newMetalDecoderOps(dev)
	if raw == nil {
		factory, ok := dev.(gpudecode.MoEFactory)
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: Metal driver has no resident MoE upload")
		}
		ops.uploadMoEExperts = func(_ int, weights []gpudecode.MoEExpert, width, hidden int, gateType, downType uint32) (qweight, error) {
			return factory.UploadDecodeMoEExperts(weights, width, hidden, gateType, downType)
		}
	} else {
		factory, ok := dev.(interface {
			MapDecodeMoEExperts(*gguf.RawFileHandle, [3]string) (gpudecode.Weight, error)
		})
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: Metal driver has no mapped MoE upload")
		}
		ops.uploadMoEExperts = func(layer int, _ []gpudecode.MoEExpert, _, _ int, _, _ uint32) (qweight, error) {
			prefix := fmt.Sprintf("blk.%d.ffn_", layer)
			return factory.MapDecodeMoEExperts(raw, [3]string{
				prefix + "gate_exps.weight", prefix + "up_exps.weight", prefix + "down_exps.weight",
			})
		}
	}
	if raw != nil {
		if factory, ok := dev.(interface {
			MapDecodeOutputWeight(*gguf.RawFileHandle, string) (gpudecode.Weight, error)
		}); ok {
			name := "output.weight"
			if _, present := raw.Tensors[name]; !present {
				name = "token_embd.weight"
			}
			ops.mapOutputWeight = func() (qweight, error) { return factory.MapDecodeOutputWeight(raw, name) }
		}
	}
	ops.groupQWeights = dev.GroupDecodeWeights
	if compactKVHead(headDim) {
		ops.kvStorage, ops.newKVBuffer = kvF16, dev.NewDecodeF16KVBuffer
	}
	for i, b := range m.Blocks {
		if b == nil || b.MoE == nil {
			return nil, fmt.Errorf("nlp/gpu: MoE layer %d has no experts", i)
		}
	}
	d, err := newQuantizedTransformer(lc, m.TokEmb, m.Norm, m.Out, len(m.Blocks), headDim, ops,
		func(i int) (nlp.QuantBlock, *nlp.QuantMoE) {
			b := m.Blocks[i]
			return nlp.QuantBlock{AttnNorm: b.AttnNorm, Wq: b.Wq, Wk: b.Wk, Wv: b.Wv, Wo: b.Wo,
				QNorm: b.QNorm, KNorm: b.KNorm, FFNNorm: b.FFNNorm}, b.MoE
		})
	if err != nil {
		return nil, err
	}
	if embedding, ok := m.MappedEmbedding(); ok {
		d.mappedEmbed = &embedding
	}
	return d, nil
}

func (d *Decoder) uploadResidentMoE(mk func([]float32) *bufSlot, layer int, b *block, moe *nlp.QuantMoE) error {
	count := len(moe.Experts)
	if d.ops.uploadMoEExperts == nil || count == 0 || moe.TopK < 1 || moe.TopK > count ||
		moe.Router == nil || !slices.Equal(moe.Router.Shape(), []int{d.d, count}) {
		return fmt.Errorf("nlp/gpu (%s): inconsistent resident MoE routing", d.ops.name)
	}
	first := moe.Experts[0]
	if first == nil || first.Gate == nil || first.Down == nil {
		return fmt.Errorf("nlp/gpu (%s): missing resident MoE weights", d.ops.name)
	}
	hidden, gateType, downType := first.Gate.Out, first.Gate.QT, first.Down.QT
	if d.residentMoE && (d.nExperts != count || d.topK != moe.TopK || d.hidden != hidden) {
		return fmt.Errorf("nlp/gpu (%s): inconsistent MoE layer geometry", d.ops.name)
	}
	weights := make([]gpudecode.MoEExpert, count)
	for i, e := range moe.Experts {
		if e == nil || e.Gate == nil || e.Up == nil || e.Down == nil ||
			e.Gate.In != d.d || e.Gate.Out != hidden || e.Up.In != d.d || e.Up.Out != hidden ||
			e.Down.In != hidden || e.Down.Out != d.d ||
			e.Gate.QT != gateType || e.Up.QT != gateType || e.Down.QT != downType {
			return fmt.Errorf("nlp/gpu (%s): incompatible MoE expert %d", d.ops.name, i)
		}
		weights[i] = gpudecode.MoEExpert{Gate: e.Gate.Weight, Up: e.Up.Weight, Down: e.Down.Weight}
	}
	bank, err := d.ops.uploadMoEExperts(layer, weights, d.d, hidden, uint32(gateType), uint32(downType))
	if err != nil {
		return err
	}
	d.qweights = append(d.qweights, bank)
	b.moeBank = bank
	b.moeRouter = d.f32Lin(mk)(moe.Router)
	d.residentMoE, d.moe = true, true
	d.nExperts, d.topK, d.hidden = count, moe.TopK, hidden
	d.routedScale = 1
	return nil
}
