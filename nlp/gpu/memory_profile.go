package gpu

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/gemmatext"
	"github.com/jxsl13/goai/internal/gptoss"
	"github.com/jxsl13/goai/internal/inkling2"
	"github.com/jxsl13/goai/internal/lfm"
	"github.com/jxsl13/goai/internal/nemotronh"
	"github.com/jxsl13/goai/internal/spark"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

// ModelMemory describes decoder residency and scratch requirements in bytes.
// Weights includes the mapped embedding and optional draft tensors. MetalWeights
// estimates the buffers Metal retains for the target stack at construction.
type ModelMemory struct {
	Weights, MetalWeights       int64
	KVPerToken                  map[kvStorage]int64
	StatePerStream              int64
	ScratchPerRow, FixedScratch int64
	TrainedContext              int
	SupportsQ8KV                bool
	Draft                       *DraftMemory
	architecture                string
	singleHistory               int64
	windowKV                    []windowKVMemory
}

type windowKVMemory struct {
	maxTokens     int
	bytesPerToken int64
}

// DraftMemory describes the extra decoder activated by an embedded MTP head.
// Its optional KV and scratch are in addition to the target decoder's state.
type DraftMemory struct {
	KVPerToken                  map[kvStorage]int64
	ScratchPerRow, FixedScratch int64
}

// ProfileGGUF estimates mapped Metal decoder memory before allocation,
// including dense, recurrent, windowed, and mixture-of-experts layouts.
func ProfileGGUF(raw *gguf.RawFileHandle) (ModelMemory, error) {
	if raw == nil || raw.RawFile == nil {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: missing GGUF for memory profile")
	}
	switch raw.Metadata["general.architecture"] {
	case "deepseek2":
		model, err := nlp.QuantDeepSeekV2FromMappedGGUF(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return deepSeekMetalMemoryProfile(raw, model, true)
	case "gemma3":
		model, c, err := loadGemma3MetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return gemma3MemoryProfile(raw, c)
	case "gpt-oss":
		model, w, err := loadGPTOSSMetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return gptossMemoryProfile(raw, w)
	case inkling2.Architecture:
		model, err := inkling2.Load(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		return inklingMemoryProfile(raw, model)
	case "lfm2", "lfm2moe", "lfm3":
		model, err := lfm.Load(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		return liquidMemoryProfile(raw, model)
	case "mixtral":
		return profileMappedMoE(raw, nlp.QuantMixtralFromMappedGGUF)
	case "qwen2moe":
		return profileMappedMoE(raw, nlp.QuantQwen2MoEFromMappedGGUF)
	case "qwen3moe":
		return profileMappedMoE(raw, nlp.QuantQwen3MoEFromMappedGGUF)
	case "nemotron_h_moe":
		model, w, err := loadNemotronHMetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return nemotronHMemoryProfile(raw, w, nemotronHMetalLayoutFor(w))
	case "spark2_5":
		model, w, err := loadSparkMetalWeights(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return sparkMemoryProfile(raw, w, sparkMetalLayoutFor(w))
	case "qwen35", "qwen35moe":
		model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return hybridMemoryProfile(raw, model)
	default:
		model, err := nlp.QuantDenseFromMappedGGUF(raw)
		if err != nil {
			return ModelMemory{}, err
		}
		defer model.Close()
		return denseMemoryProfile(raw, model)
	}
}

// KVBytes returns the bytes for one token of the selected compact KV storage.
func (m ModelMemory) KVBytes(q8 bool) int64 {
	if q8 {
		return m.KVPerToken[kvQ8]
	}
	return m.KVPerToken[kvF16]
}

func newMemoryProfile(raw *gguf.RawFileHandle, layers int) ModelMemory {
	arch, _ := raw.Metadata["general.architecture"].(string)
	m := ModelMemory{architecture: arch}
	_, separateOutput := raw.Tensors["output.weight"]
	for name, tensor := range raw.Tensors {
		m.Weights += int64(len(tensor.Data))
		if name == "token_embd.weight" && separateOutput {
			continue // the host gathers embedding rows from the shared mapping
		}
		if key, ok := strings.CutPrefix(name, "blk."); ok {
			index, _, _ := strings.Cut(key, ".")
			if i, err := strconv.Atoi(index); err == nil && i >= layers {
				continue // optional next-token predictor, allocated when selected
			}
		}
		m.MetalWeights += projectionBackingBytes(raw, name, tensor)
	}
	return m
}

func projectionBackingBytes(raw *gguf.RawFileHandle, name string, value gguf.QuantTensor) int64 {
	if len(value.Shape) >= 2 {
		if pages, _, ok := raw.MappedTensorPages(name); ok {
			return int64(len(pages))
		}
	}
	return int64(len(value.Data))
}

func contextLength(raw *gguf.RawFileHandle, arch string) (int, error) {
	var n int64
	switch v := raw.Metadata[arch+".context_length"].(type) {
	case uint32:
		n = int64(v)
	case uint64:
		n = int64(min(v, math.MaxInt32))
	case int32:
		n = int64(v)
	case int64:
		n = min(v, math.MaxInt32)
	}
	if n <= 0 {
		return 0, fmt.Errorf("nlp/gpu: %s GGUF has no context_length", arch)
	}
	return int(n), nil
}

func memoryKVByStorage(heads, width, layers int, q8 bool) (map[kvStorage]int64, error) {
	if heads < 1 || width < 1 || layers < 0 ||
		int64(heads) > math.MaxInt32/int64(width) {
		return nil, fmt.Errorf("nlp/gpu: invalid KV memory geometry")
	}
	row := int64(heads) * int64(width)
	if int64(layers) > math.MaxInt64/8/row {
		return nil, fmt.Errorf("nlp/gpu: KV memory geometry exceeds addressable memory")
	}
	result := map[kvStorage]int64{
		kvF32: 2 * int64(layers) * kvF32.bytesFor(row),
		kvF16: 2 * int64(layers) * kvF16.bytesFor(row),
	}
	if q8 {
		result[kvQ8] = 2 * int64(layers) * kvQ8.bytesFor(row)
	}
	return result, nil
}

func decoderScratchBytes(dim, q, kv, hidden, experts, shared int, fusedQKV, biasedResidual bool) int64 {
	d := Decoder{
		d: dim, qDim: q, kvDim: kv, hidden: hidden,
		nExperts: experts, moeSharedWidth: shared, moe: experts > 0, residentMoE: experts > 0,
		separateQKVOnly: !fusedQKV,
		qweights:        []qweight{nil}, // quantized projections use residual scratch
	}
	var bytes int64
	d.makeScratch(func(n int) *bufSlot {
		bytes += 4 * int64(n)
		return nil
	}, 1)
	if biasedResidual {
		bytes += 4
	}
	return bytes
}

func denseMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantLlama) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(model.Blocks))
	m.TrainedContext = c.Ctx
	width, heads := quantHeadDim(model), c.KVHeads
	if heads == 0 {
		heads = c.Heads
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(heads, width, len(model.Blocks), false)
	if err != nil || width < 1 || c.Heads < 1 || c.Heads > math.MaxInt32/width {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid dense memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, c.Heads*width, heads*width, c.Hidden, 0, 0, true,
		c.ResidualMult != 0 && c.ResidualMult != 1)
	m.FixedScratch = m.ScratchPerRow + 4*int64(c.Vocab) + 2*int64(width)
	return m, nil
}

func deepSeekMetalMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantDeepSeekV2, compact bool) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(model.Blocks))
	m.TrainedContext = c.Ctx
	if c.Dim < 1 || c.Heads < 1 || c.KVLoraRank < 1 || c.QKNope < 1 || c.QKRope < 1 || c.VHead < 1 {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid DeepSeek-V2 memory geometry")
	}
	cacheValues := int64(c.Heads) * (int64(c.QKNope) + int64(c.QKRope) + int64(c.VHead))
	if compact {
		cacheValues = int64(c.KVLoraRank) + int64(c.QKRope)
	}
	if cacheValues > math.MaxInt64/4/int64(max(1, len(model.Blocks))) {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: DeepSeek-V2 KV memory exceeds addressable size")
	}
	cacheValues *= int64(len(model.Blocks))
	m.KVPerToken = map[kvStorage]int64{kvF32: 4 * cacheValues}
	if compact {
		m.KVPerToken[kvF16] = 2 * cacheValues
	}
	hidden, shared, experts := max(c.FFN, c.MoEHidden), 0, 0
	for i, layer := range model.Blocks {
		if compact || layer.WkvB == nil {
			// The decoder uploads absorbed or reconstructed KV projections
			// in Float32 in place of the corresponding quantized file tensors.
			prefix := "blk." + strconv.Itoa(i) + ".attn_"
			for _, suffix := range []string{"kv_b.weight", "k_b.weight", "v_b.weight"} {
				name := prefix + suffix
				if weight, ok := raw.Tensors[name]; ok {
					m.MetalWeights -= projectionBackingBytes(raw, name, weight)
				}
			}
			m.MetalWeights += 4 * int64(c.Heads) * int64(c.KVLoraRank) * (int64(c.QKNope) + int64(c.VHead))
		}
		if layer.Dense != nil {
			hidden = max(hidden, layer.Dense.Gate.Out)
		}
		if layer.MoE != nil {
			experts = max(experts, len(layer.MoE.Experts))
			if layer.MoE.Shared != nil {
				shared = max(shared, layer.MoE.Shared.Gate.Out)
			}
		}
	}
	d := Decoder{
		d: c.Dim, h: c.Heads, qDim: c.Dim, kvDim: c.Dim, hidden: max(hidden, shared),
		mla: true, mlaCompact: compact, qLoRA: c.QLoraRank, kvLoRA: c.KVLoraRank,
		qkNope: c.QKNope, qkRope: c.QKRope, qkHead: c.QKNope + c.QKRope, vHead: c.VHead,
		moe: experts > 0, residentMoE: experts > 0, nExperts: experts, moeSharedWidth: shared,
		qweights: []qweight{nil},
	}
	d.makeScratch(func(n int) *bufSlot {
		m.ScratchPerRow += 4 * int64(n)
		return nil
	}, 1)
	m.FixedScratch = m.ScratchPerRow + 4*int64(c.Vocab) + 2*int64(c.QKRope+c.Dim/c.Heads)
	return m, nil
}

func gemma3MemoryProfile(raw *gguf.RawFileHandle, c gemmatext.DenseModel) (ModelMemory, error) {
	first := c.Layers[0]
	m := newMemoryProfile(raw, len(c.Layers))
	m.TrainedContext = c.Context
	var err error
	m.KVPerToken, err = memoryKVByStorage(first.KVHeads, first.HeadWidth, len(c.Layers), false)
	if err != nil || first.Heads < 1 || first.Heads > math.MaxInt32/first.HeadWidth {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Gemma 3 memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, first.Heads*first.HeadWidth, first.KVHeads*first.HeadWidth,
		first.Gate.Out, 0, 0, false, false)
	m.FixedScratch = m.ScratchPerRow + 4*(int64(c.Embedding.Shape[0])+int64(first.HeadWidth))
	return m, nil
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

func inklingMemoryProfile(raw *gguf.RawFileHandle, model *inkling2.Model) (ModelMemory, error) {
	c := model.Layout
	if err := validateInklingMetalLayout(c); err != nil {
		return ModelMemory{}, err
	}
	m := newMemoryProfile(raw, len(c.Physical))
	m.TrainedContext = c.Context
	var fullKVHeads int
	for _, visit := range c.Visits {
		layer := c.Physical[visit.Layer]
		if layer.Window == 0 {
			fullKVHeads += layer.KVHeads
		} else {
			m.windowKV = append(m.windowKV, windowKVMemory{maxTokens: layer.Window,
				bytesPerToken: 4 * int64(layer.KVHeads) * int64(layer.HeadDim)})
		}
		width := int64(layer.KVHeads) * int64(layer.HeadDim)
		m.StatePerStream += 8 * (width + int64(c.Dim)) * int64(c.ConvTaps-1)
	}
	attention := 1
	if fullKVHeads == 0 {
		attention = 0
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(max(1, fullKVHeads), 128, attention, false)
	if err != nil {
		return ModelMemory{}, err
	}
	// The generated unit normalization vector is not in the checkpoint.
	m.FixedScratch = 4 * int64(c.Dim)
	d := inklingMetalDecoder{model: model}
	d.allocateScratch(func(_ *buffer, length int) {
		m.FixedScratch += 4 * int64(length)
	})
	return m, nil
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
	if err != nil || c.Heads < 1 || c.Heads > math.MaxInt32/c.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Liquid memory geometry")
	}
	m.ScratchPerRow = decoderScratchBytes(c.Dim, c.Heads*c.HeadDim, c.KVHeads*c.HeadDim,
		c.Hidden, c.Experts, 0, false, false)
	m.FixedScratch = m.ScratchPerRow + 4*(int64(c.Vocab)+int64(c.HeadDim))
	return m, nil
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

func nemotronHMemoryProfile(raw *gguf.RawFileHandle, w nemotronh.Weights, layout nemotronHMetalLayout) (ModelMemory, error) {
	m := newMemoryProfile(raw, len(w.Layers))
	m.TrainedContext = w.Context
	m.StatePerStream = layout.stateBytes
	if w.HeadDim < 1 || layout.heads > math.MaxInt32/w.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Nemotron-H memory geometry")
	}
	attention := 1
	if layout.totalKVHeads == 0 {
		attention = 0
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(max(1, layout.totalKVHeads), w.HeadDim, attention, false)
	if err != nil {
		return ModelMemory{}, err
	}
	row := decoderScratchBytes(w.Dim, layout.heads*w.HeadDim, layout.kvHeads*w.HeadDim,
		layout.hidden, 0, 0, layout.packed, false)
	m.FixedScratch = row + 4*int64(w.Embedding.Shape[0])
	m.ScratchPerRow = row
	for _, width := range layout.widths {
		m.ScratchPerRow += 4 * int64(width)
	}
	return m, nil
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

func hybridMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantQwen35) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(c.Recurrent))
	m.MetalWeights += hybridRepackedWeightBytes(raw, model)
	var err error
	m.TrainedContext, err = contextLength(raw, m.architecture)
	if err != nil {
		return ModelMemory{}, err
	}
	m.SupportsQ8KV = compactKVHead(c.HeadDim)
	recurrent := 0
	for _, layer := range c.Recurrent {
		if layer {
			recurrent++
		}
	}
	m.KVPerToken, err = memoryKVByStorage(c.KVHeads, c.HeadDim, len(c.Recurrent)-recurrent, m.SupportsQ8KV)
	if err != nil {
		return ModelMemory{}, err
	}
	if c.StateDim < 1 || c.ValueHeads < 1 || c.KeyHeads < 1 || c.ConvKernel < 2 ||
		c.ValueHeads > math.MaxInt32/c.StateDim/c.StateDim || c.KeyHeads > math.MaxInt32/c.StateDim/2 ||
		c.Heads < 1 || c.Heads > math.MaxInt32/c.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Qwen3.5 memory geometry")
	}
	// A lone stream has two convolution histories for decode/verification.
	convWidth := (2*int64(c.KeyHeads) + int64(c.ValueHeads)) * int64(c.StateDim)
	history := 4 * int64(c.ConvKernel-1) * convWidth
	m.StatePerStream = int64(recurrent) * (4*int64(c.ValueHeads)*int64(c.StateDim)*int64(c.StateDim) + history)
	m.singleHistory = int64(recurrent) * history
	m.ScratchPerRow, m.FixedScratch = hybridScratchBytes(model)
	if draft, err := model.MTP(); err == nil && draft != nil {
		dc := draft.Decoder.Config
		kv, err := memoryKVByStorage(dc.KVHeads, dc.HeadDim, 1, m.SupportsQ8KV)
		if err != nil {
			return ModelMemory{}, err
		}
		row, fixed := hybridScratchBytes(&draft.Decoder)
		m.Draft = &DraftMemory{KVPerToken: kv, ScratchPerRow: row + 12*int64(dc.Dim),
			FixedScratch: fixed + 12*int64(dc.Dim) + int64(len(draft.Decoder.Out.Weight))}
	}
	return m, nil
}

// The Metal constructor uploads the transposed convolution filters and
// combines split recurrent gates. Those buffers do not retain GGUF pages.
func hybridRepackedWeightBytes(raw *gguf.RawFileHandle, model *nlp.QuantQwen35) int64 {
	var delta int64
	for i, layer := range model.Layers {
		d := layer.DeltaNet
		if d == nil {
			continue
		}
		prefix := "blk." + strconv.Itoa(i) + "."
		conv := prefix + "ssm_conv1d.weight"
		delta += 4*int64(len(d.Conv)) - projectionBackingBytes(raw, conv, raw.Tensors[conv])

		packed := prefix + "ssm_beta_alpha.weight"
		if value, ok := raw.Tensors[packed]; ok {
			if d.BetaAlphaF32 != nil {
				delta += 4*int64(d.BetaAlphaF32.Numel()) - projectionBackingBytes(raw, packed, value)
			}
			continue
		}
		beta, alpha := prefix+"ssm_beta.weight", prefix+"ssm_alpha.weight"
		betaWeight, alphaWeight := raw.Tensors[beta], raw.Tensors[alpha]
		bytes := int64(len(betaWeight.Data)) + int64(len(alphaWeight.Data))
		if d.BetaAlphaF32 != nil {
			bytes = 4 * int64(d.BetaAlphaF32.Numel())
		}
		delta += bytes - projectionBackingBytes(raw, beta, betaWeight) - projectionBackingBytes(raw, alpha, alphaWeight)
	}
	return delta
}

func hybridScratchBytes(model *nlp.QuantQwen35) (row, fixed int64) {
	c := model.Config
	q, kv := c.Heads*c.HeadDim, c.KVHeads*c.HeadDim
	experts, shared, hidden := 0, 0, c.Hidden
	if len(model.Layers) > 0 && model.Layers[0].MoE != nil {
		moe := model.Layers[0].MoE
		experts, hidden = len(moe.Experts), moe.Experts[0].Gate.Out
		if moe.Shared != nil {
			shared = moe.Shared.Gate.Out
		}
	}
	widths := qwen35ScratchWidths(c, model.Layers)
	row = decoderScratchBytes(c.Dim, q, kv, hidden, experts, shared, false, false)
	for _, width := range widths {
		row += 4 * int64(width)
	}
	return row, row + 4*int64(c.Vocab) + 2*int64(c.RopeDim)
}

func qwen35ScratchWidths(c nlp.Qwen35Config, layers []*nlp.QuantQwen35Layer) [11]int {
	q, key, value := c.Heads*c.HeadDim, c.KeyHeads*c.StateDim, c.ValueHeads*c.StateDim
	var qkv, z int
	for _, layer := range layers {
		delta := layer.DeltaNet
		if delta == nil {
			continue
		}
		if delta.QKVGate != nil {
			qkv = max(qkv, 2*key+2*value)
		} else {
			qkv, z = max(qkv, 2*key+value), value
		}
	}
	return [11]int{2 * q, q, qkv, z, 2 * c.ValueHeads, key, key, value, c.ValueHeads, c.ValueHeads, value}
}

const decoderMemoryReserve = 128 << 20

func (m ModelMemory) stateBytes(slots int) int64 {
	if slots == 1 {
		return m.StatePerStream + m.singleHistory
	}
	return int64(slots) * m.StatePerStream
}

func (m ModelMemory) fitContext(request, defaultLimit, slots int, storage kvStorage, budget int64, known bool, poolBytes int64) (int, error) {
	if m.TrainedContext <= 0 || request < 0 || request > m.TrainedContext {
		return 0, fmt.Errorf("nlp/gpu: %s cache limit %d outside [0,%d]", m.architecture, request, m.TrainedContext)
	}
	perToken, ok := m.KVPerToken[storage]
	if slots < 1 || !ok || poolBytes < 0 || perToken > math.MaxInt64/int64(slots) ||
		m.StatePerStream > math.MaxInt64/int64(slots) {
		return 0, fmt.Errorf("nlp/gpu: invalid %s decoder memory geometry", m.architecture)
	}
	context := m.TrainedContext
	if known {
		budget = max(0, budget)
		reserve := max(decoderMemoryReserve, m.FixedScratch)
		weights := max(m.Weights, m.MetalWeights)
		if weights > math.MaxInt64-reserve {
			return 0, fmt.Errorf("nlp/gpu: %s weights exceed addressable memory", m.architecture)
		}
		base := weights + reserve
		if state := m.stateBytes(slots); state > math.MaxInt64-base {
			return 0, fmt.Errorf("nlp/gpu: %s recurrent state exceeds addressable memory", m.architecture)
		}
		fixed := base + m.stateBytes(slots)
		kv := int64(slots) * perToken
		if poolBytes > 0 {
			if fixed > budget || poolBytes > budget-fixed {
				return 0, fmt.Errorf("nlp/gpu: %s KV pool %d exceeds remaining working-set budget %d", m.architecture, poolBytes, budget-fixed)
			}
			fixed += poolBytes
			kv = 0
		}
		if fixed > budget {
			context = 0
		} else if len(m.windowKV) != 0 {
			// A local cache stops growing when its ring reaches capacity.
			// Search for the first context that crosses the available budget.
			context = sort.Search(context, func(i int) bool {
				return !m.contextFits(i+1, slots, kv, budget-fixed)
			})
		} else if kv > 0 {
			context = int(min(int64(context), (budget-fixed)/kv))
		}
		if context == 0 || request > context {
			return 0, fmt.Errorf("nlp/gpu: %s context limit %d exceeds the estimated GPU working-set budget: %d bytes available, %d bytes reserved, KV costs %d bytes/token; largest context that fits is %d tokens",
				m.architecture, request, budget, fixed, kv, context)
		}
	}
	if request > 0 {
		return request, nil
	}
	return min(defaultLimit, context), nil
}

func (m ModelMemory) contextFits(context, slots int, linearKV, budget int64) bool {
	if linearKV > budget/int64(context) {
		return false
	}
	budget -= linearKV * int64(context)
	for _, window := range m.windowKV {
		rows := int64(min(window.maxTokens, context))
		if window.bytesPerToken > budget/int64(slots)/rows {
			return false
		}
		budget -= window.bytesPerToken * rows * int64(slots)
	}
	return true
}

func decoderMemoryBudget(dev any) (int64, bool) {
	if memory, ok := dev.(backend.MemoryProber); ok {
		return memory.AvailableMemory()
	}
	return 0, false
}

// ProjectedMetalBytes estimates the initial contiguous Metal allocation. It
// excludes lazy prefill scratch, graph temporaries, and optional weight caches.
func (m ModelMemory) ProjectedMetalBytes(context, slots int) int64 {
	total := m.MetalWeights + m.FixedScratch + m.stateBytes(slots) + int64(context)*int64(slots)*m.KVPerToken[kvF16]
	for _, window := range m.windowKV {
		total += int64(min(window.maxTokens, context)) * int64(slots) * window.bytesPerToken
	}
	return total
}
