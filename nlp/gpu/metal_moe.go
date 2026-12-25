package gpu

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// NewQwen2MoEMetal uploads an in-memory Qwen2-MoE model to Metal. It packs the
// routed experts as Q8_0 and records routing, selected experts and the gated
// shared expert on the device. Supported head widths use a binary16 KV cache.
func NewQwen2MoEMetal(m *nlp.Qwen2MoE) (*Decoder, error) {
	if m == nil || m.Config.Heads <= 0 || m.Config.Dim <= 0 || m.Config.Dim%m.Config.Heads != 0 {
		return nil, fmt.Errorf("nlp/gpu: invalid Qwen2-MoE head geometry")
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	factory, ok := dev.(gpudecode.MoEFactory)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal driver has no resident MoE upload")
	}
	ops := newMetalDecoderOps(dev)
	ops.uploadMoEExperts = func(_ int, weights []gpudecode.MoEExpert, width, hidden int, gateType, downType uint32) (qweight, error) {
		return factory.UploadDecodeMoEExperts(weights, width, hidden, gateType, downType)
	}
	if compactKVHead(m.Config.Dim / m.Config.Heads) {
		ops.kvStorage, ops.newKVBuffer = kvF16, dev.NewDecodeF16KVBuffer
	}
	return newQwen2MoEDecoder(m, ops)
}

// NewDeepSeekV2Metal prepares a DeepSeek-V2 model for Metal.
// Rectangular attention and the reconstructed KV cache use float32. Routed
// experts are packed as Q8_0 and only the selected experts are read on the GPU.
func NewDeepSeekV2Metal(m *nlp.DeepSeekV2) (*Decoder, error) {
	if m == nil || m.Config.QLoraRank < 0 || m.Config.KVLoraRank <= 0 {
		return nil, fmt.Errorf("nlp/gpu: DeepSeek-V2 Metal requires a valid query and KV projection configuration")
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	ops := newMetalDecoderOps(dev)
	for _, b := range m.Blocks {
		if b == nil {
			return nil, fmt.Errorf("nlp/gpu: DeepSeek-V2 has a missing block")
		}
		if b.MoE == nil {
			continue
		}
		factory, ok := dev.(gpudecode.MoEFactory)
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: Metal driver has no resident MoE upload")
		}
		ops.uploadMoEExperts = func(_ int, weights []gpudecode.MoEExpert, width, hidden int, gateType, downType uint32) (qweight, error) {
			return factory.UploadDecodeMoEExperts(weights, width, hidden, gateType, downType)
		}
		break
	}
	return newDeepSeekV2Decoder(m, ops)
}

func (d *Decoder) uploadQ8Experts(layer int, experts []*nn.SwiGLU) (qweight, error) {
	if len(experts) == 0 || len(experts) != d.nExperts {
		return nil, fmt.Errorf("nlp/gpu(%s): layer %d expert count does not match router geometry", d.ops.name, layer)
	}
	first := experts[0]
	if first == nil || first.Wgate == nil || len(first.Wgate.Shape()) != 2 {
		return nil, fmt.Errorf("nlp/gpu(%s): layer %d has no expert gate", d.ops.name, layer)
	}
	hidden := first.Wgate.Shape()[1]
	weights := make([]gpudecode.MoEExpert, len(experts))
	for i, expert := range experts {
		if expert == nil {
			return nil, fmt.Errorf("nlp/gpu(%s): layer %d missing expert %d", d.ops.name, layer, i)
		}
		encoded := [...]*[]byte{&weights[i].Gate, &weights[i].Up, &weights[i].Down}
		want := [...]tensor.Shape{{d.d, hidden}, {d.d, hidden}, {hidden, d.d}}
		for part, w := range [...]*tensor.Tensor{expert.Wgate, expert.Wup, expert.Wdown} {
			if w == nil || !slices.Equal(w.Shape(), want[part]) {
				return nil, fmt.Errorf("nlp/gpu(%s): layer %d expert %d projection %d has invalid dimensions", d.ops.name, layer, i, part)
			}
			matrix, err := w.Transpose(0, 1)
			if err != nil {
				return nil, err
			}
			data, err := gguf.Quantize(matrix, gguf.Q8_0)
			if err != nil {
				return nil, fmt.Errorf("nlp/gpu(%s): layer %d expert %d projection %d: %w", d.ops.name, layer, i, part, err)
			}
			*encoded[part] = data
		}
	}
	bank, err := d.ops.uploadMoEExperts(layer, weights, d.d, hidden, uint32(gguf.Q8_0), uint32(gguf.Q8_0))
	if err != nil {
		return nil, err
	}
	d.qweights = append(d.qweights, bank)
	return bank, nil
}

// NewQuantMixtralMetal uploads a quantized Mixtral to Metal. The router and
// selected experts run in the same recorded graph as attention. Q3_K through
// Q6_K banks require 256-aligned dimensions and matching gate/up formats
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
// quantized expert banks, and a binary16 KV cache for supported head widths.
// Keep raw open until Decoder.Release. A context limit of zero
// uses the checkpoint's declared context size.
func NewQuantQwen3MoEMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	model, err := nlp.QuantQwen3MoEFromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	return newMappedQuantMoEMetal(model, raw, contextLimit)
}

// NewQuantQwen2MoEMetalFromGGUF serves Qwen2-MoE with mapped quantized
// experts, GPU routing, and a binary16 KV cache for eligible head widths.
// Keep raw open until Decoder.Release. A zero limit uses the model's context.
func NewQuantQwen2MoEMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	model, err := nlp.QuantQwen2MoEFromMappedGGUF(raw)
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
	headDim, err := quantMoEHeadDim(m)
	if err != nil {
		return nil, err
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	cfg := m.Config
	if raw != nil {
		memory, err := mappedMoEMemoryProfile(raw, m, headDim)
		if err != nil {
			return nil, err
		}
		storage := kvF32
		if compactKVHead(headDim) {
			storage = kvF16
		}
		budget, known := decoderMemoryBudget(dev)
		if _, err := memory.fitContext(cfg.Ctx, cfg.Ctx, 1, storage, budget, known, 0); err != nil {
			return nil, err
		}
	}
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
	} else if err := configureMappedMetalMoE(&ops, dev, raw); err != nil {
		return nil, err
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
				Bq: b.Bq, Bk: b.Bk, Bv: b.Bv,
				QNorm: b.QNorm, KNorm: b.KNorm, FFNNorm: b.FFNNorm}, b.MoE
		})
	if err != nil {
		return nil, err
	}
	if embedding, ok := m.MappedEmbedding(); ok {
		d.mappedEmbed = embedding
	}
	return d, nil
}

func quantMoEHeadDim(m *nlp.QuantMixtral) (int, error) {
	if m == nil || len(m.Blocks) == 0 || m.Config.Heads <= 0 {
		return 0, fmt.Errorf("nlp/gpu: invalid quantized MoE")
	}
	first := m.Blocks[0]
	if first == nil || first.Wq == nil || first.Wq.Out < m.Config.Heads || first.Wq.Out%m.Config.Heads != 0 {
		return 0, fmt.Errorf("nlp/gpu: invalid quantized MoE query width")
	}
	return first.Wq.Out / m.Config.Heads, nil
}

func configureMappedMetalMoE(ops *backendOps, dev gpudecode.MetalFactory, raw *gguf.RawFileHandle) error {
	factory, ok := dev.(interface {
		MapDecodeMoEExperts(*gguf.RawFileHandle, [3]string) (gpudecode.Weight, error)
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal driver has no mapped MoE upload")
	}
	ops.uploadMoEExperts = func(layer int, _ []gpudecode.MoEExpert, _, _ int, _, _ uint32) (qweight, error) {
		prefix := fmt.Sprintf("blk.%d.ffn_", layer)
		return factory.MapDecodeMoEExperts(raw, [3]string{
			prefix + "gate_exps.weight", prefix + "up_exps.weight", prefix + "down_exps.weight",
		})
	}
	if factory, ok := dev.(interface {
		MapDecodeWeight(*gguf.RawFileHandle, string) (gpudecode.Weight, error)
	}); ok {
		name := "output.weight"
		if _, present := raw.Tensors[name]; !present {
			name = "token_embd.weight"
		}
		ops.mapOutputWeight = func() (qweight, error) { return factory.MapDecodeWeight(raw, name) }
	}
	return nil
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
	if shared := moe.Shared; shared != nil {
		if shared.Gate == nil || shared.Up == nil || shared.Down == nil ||
			shared.Gate.In != d.d || shared.Gate.Out < 1 ||
			shared.Up.In != d.d || shared.Up.Out != shared.Gate.Out ||
			shared.Down.In != shared.Gate.Out || shared.Down.Out != d.d {
			return fmt.Errorf("nlp/gpu (%s): inconsistent quantized shared expert geometry", d.ops.name)
		}
		if moe.SharedGate != nil && !slices.Equal(moe.SharedGate.Shape(), []int{d.d, 1}) {
			return fmt.Errorf("nlp/gpu (%s): inconsistent shared expert sigmoid gate geometry", d.ops.name)
		}
	}
	if math.IsNaN(moe.RawWeightsScale) || moe.RawWeightsScale < 0 || moe.RawWeightsScale > math.MaxFloat32 {
		return fmt.Errorf("nlp/gpu (%s): invalid MoE weight scale %g", d.ops.name, moe.RawWeightsScale)
	}
	raw := moe.RawWeightsScale > 0
	scale := float32(1)
	if raw {
		scale = float32(moe.RawWeightsScale)
	}
	if d.residentMoE && (d.nExperts != count || d.topK != moe.TopK || d.hidden != hidden ||
		d.moeRaw != raw || d.routedScale != scale) {
		return fmt.Errorf("nlp/gpu (%s): inconsistent MoE layer geometry", d.ops.name)
	}
	bank, err := d.uploadQuantExpertBank(layer, moe.Experts, hidden, gateType, downType)
	if err != nil {
		return err
	}
	d.qweights = append(d.qweights, bank)
	b.moeBank = bank
	b.moeRouter = d.f32Lin(mk)(moe.Router)
	d.residentMoE, d.moe = true, true
	d.nExperts, d.topK, d.hidden = count, moe.TopK, hidden
	d.moeRaw, d.routedScale = raw, scale
	return nil
}

func (d *Decoder) uploadQuantExpertBank(layer int, experts []*nn.QuantSwiGLU, hidden int, gateType, downType gguf.QuantType) (qweight, error) {
	weights := make([]gpudecode.MoEExpert, len(experts))
	for i, e := range experts {
		if e == nil || e.Gate == nil || e.Up == nil || e.Down == nil ||
			e.Gate.In != d.d || e.Gate.Out != hidden || e.Up.In != d.d || e.Up.Out != hidden ||
			e.Down.In != hidden || e.Down.Out != d.d ||
			e.Gate.QT != gateType || e.Up.QT != gateType || e.Down.QT != downType {
			return nil, fmt.Errorf("nlp/gpu (%s): incompatible MoE expert %d", d.ops.name, i)
		}
		weights[i] = gpudecode.MoEExpert{Gate: e.Gate.Weight, Up: e.Up.Weight, Down: e.Down.Weight}
	}
	return d.ops.uploadMoEExperts(layer, weights, d.d, hidden, uint32(gateType), uint32(downType))
}

func (d *Decoder) uploadSharedExpert(mk func([]float32) *bufSlot, qlin func(*nn.QuantLinear) linear, b *block, moe *nlp.QuantMoE) {
	shared := moe.Shared
	if shared == nil {
		return
	}
	b.moeShared = d.sharedExpertFFN(shared, qlin)
	b.moeSharedWidth = shared.Gate.Out
	d.moeSharedWidth = max(d.moeSharedWidth, b.moeSharedWidth)
	if moe.SharedGate != nil {
		b.moeSharedGate = d.f32Lin(mk)(moe.SharedGate)
	}
}

func profileMappedMoE(raw *gguf.RawFileHandle, load func(*gguf.RawFileHandle) (*nlp.QuantMixtral, error)) (ModelMemory, error) {
	model, err := load(raw)
	if err != nil {
		return ModelMemory{}, err
	}
	defer model.Close()
	width, err := quantMoEHeadDim(model)
	if err != nil {
		return ModelMemory{}, err
	}
	return mappedMoEMemoryProfile(raw, model, width)
}

func mappedMoEMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantMixtral, headDim int) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(model.Blocks))
	m.TrainedContext = c.Ctx
	heads := c.KVHeads
	if heads == 0 {
		heads = c.Heads
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(heads, headDim, len(model.Blocks), false)
	m.f32KV = !compactKVHead(headDim)
	if err != nil {
		return ModelMemory{}, err
	}
	var experts, shared int
	var groupedQKV int64
	for _, block := range model.Blocks {
		if block == nil || block.MoE == nil {
			continue
		}
		groupedQKV += residentMoEQKVExpansionBytes(block.Wq, block.Wk, block.Wv)
		experts = max(experts, len(block.MoE.Experts))
		if s := block.MoE.Shared; s != nil {
			shared = max(shared, s.Gate.Out)
		}
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, c.Heads*headDim, heads*headDim, c.Hidden,
		experts, shared, true, false)
	m.FixedScratch = m.ScratchPerRow + 4*int64(c.Vocab) + 2*int64(headDim) + groupedQKV
	return m, nil
}

// The mapped MoE constructor uploads its attention projections. A
// mixed Q4_K/Q6_K group also retains an FP16 expansion for prefill.
func residentMoEQKVExpansionBytes(q, k, v *nn.QuantLinear) int64 {
	if q == nil || k == nil || v == nil || q.QT == k.QT && q.QT == v.QT {
		return 0
	}
	var rows int64
	for _, weight := range [3]*nn.QuantLinear{q, k, v} {
		if (weight.QT != gguf.Q4_K && weight.QT != gguf.Q6_K) ||
			weight.In != q.In || weight.Out < 1 {
			return 0
		}
		rows += int64(weight.Out)
	}
	if q.In < 1 || int64(q.In) > math.MaxInt32/2/rows {
		return 0
	}
	return 2 * rows * int64(q.In)
}

// sharedExpertFFN uploads a shared expert. Where the backend allows it, gate and
// up become one packed [gate|up] matrix, read by one GEMV instead of two.
func (d *Decoder) sharedExpertFFN(shared *nn.QuantSwiGLU, qlin func(*nn.QuantLinear) linear) moeFFN {
	if packed, gate, up := d.packSharedGateUp(shared.Gate, shared.Up); packed != nil {
		d.packedShared = true
		return moeFFN{wGU: packed, wG: gate, wU: up, wD: qlin(shared.Down)}
	}
	return moeFFN{wG: qlin(shared.Gate), wU: qlin(shared.Up), wD: qlin(shared.Down)}
}

// packSharedGateUp uploads gate and up as one weight with the gate rows first.
// It also returns borrowed views of the two halves. All three are nil when
// the backend or the quantization does not allow it.
func (d *Decoder) packSharedGateUp(gate, up *nn.QuantLinear) (packed, gateRows, upRows linear) {
	if d.ops.weightRows == nil || d.ops.uploadQWeight == nil || gate == nil || up == nil ||
		gate.QT != up.QT || gate.In != up.In || gate.Out != up.Out || gate.In%256 != 0 ||
		gate.Out < 512 || gate.Out%8 != 0 || gate.Out > math.MaxInt32/2 ||
		len(gate.Weight) > math.MaxInt32-len(up.Weight) {
		return nil, nil, nil
	}
	switch gate.QT {
	case gguf.Q4_K, gguf.Q6_K, gguf.Q4_0, gguf.Q5_K, gguf.Q8_0:
	default:
		return nil, nil, nil
	}
	weight := make([]byte, 0, len(gate.Weight)+len(up.Weight))
	weight = append(append(weight, gate.Weight...), up.Weight...)
	w, err := d.ops.uploadQWeight(weight, uint32(gate.QT), 2*gate.Out, gate.In)
	if err != nil {
		return nil, nil, nil
	}
	g, errGate := d.ops.weightRows(w, 0, gate.Out)
	u, errUp := d.ops.weightRows(w, gate.Out, up.Out)
	if errGate != nil || errUp != nil {
		_ = w.Close()
		return nil, nil, nil
	}
	d.qweights = append(d.qweights, w)
	return quantLinear{w: w}, quantLinear{w: g}, quantLinear{w: u}
}
