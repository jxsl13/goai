package gpu

import (
	"fmt"
	"math"
	"strconv"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func hybridMemoryProfile(raw *gguf.RawFileHandle, model *nlp.QuantQwen35) (ModelMemory, error) {
	c := model.Config
	m := newMemoryProfile(raw, len(c.Recurrent))
	m.MetalWeights += hybridRepackedWeightBytes(raw, model)
	// Budget the optional single-row router alongside the prefill weights.
	if len(model.Layers) == 40 && c.Dim == routerWidth && qwen35MLX4Experts(raw, len(model.Layers)) {
		m.MetalWeights += int64(len(model.Layers)) * routerPackedSize * 4
	}
	routed := 0
	for _, layer := range model.Layers {
		if layer.MoE != nil {
			m.addRoutedDecodeWeights(layer.MoE)
			routed++
		}
	}
	if routed > 0 && routed == len(model.Layers) {
		moe := model.Layers[0].MoE
		m.routed = routedExperts(raw, len(c.Recurrent), moe.TopK)
		m.MergedExpertRow = mergedExpertRowBytes(c.Dim, moe.Experts[0].Gate.Out, len(moe.Experts), moe.TopK)
	}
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
	m.logitRowBytes = 4 * int64(c.Vocab)
	m.ScratchPerRow, m.FixedScratch = hybridScratchBytes(model)
	if draft, err := model.MTP(); err == nil && draft != nil {
		dc := draft.Decoder.Config
		kv, err := memoryKVByStorage(dc.KVHeads, dc.HeadDim, 1, m.SupportsQ8KV)
		if err != nil {
			return ModelMemory{}, err
		}
		row, fixed := hybridScratchBytes(&draft.Decoder)
		m.Draft = &DraftMemory{KVPerToken: kv, ScratchPerRow: row + 12*int64(dc.Dim),
			FixedScratch:   fixed + 12*int64(dc.Dim) + int64(len(draft.Decoder.Out.Weight)),
			StatePerStream: 16 * int64(dc.Dim)}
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

func qwen35ScratchWidths(c nlp.Qwen35Config, layers []*nlp.QuantQwen35Layer) [qwen35ScratchCount]int {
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
	return [qwen35ScratchCount]int{2 * q, qkv, z, 2 * c.ValueHeads, key, key, value, c.ValueHeads, c.ValueHeads, value}
}
