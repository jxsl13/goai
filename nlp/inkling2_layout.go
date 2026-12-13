package nlp

import (
	"fmt"
	"math"
)

const inkling2Architecture = "inkling2_loop"

type inkling2Layout struct {
	context, dim, layers, residualBlock, convTaps int
	vocab, paddedVocab, experts                   int
	coreStart, coreEnd, passes, gateRank          int
	window, relativeDim, relativeExtent, logFloor int
	eps, qkClip, relativeClip, logAlpha           float32
	situBeta, situLinearBeta, expertScale, cap    float32
	physical                                      []inkling2LayerLayout
	visits                                        []inkling2Visit
}

type inkling2LayerLayout struct {
	heads, kvHeads, headDim, hidden, topK int
	window, relativeRows                  int
}

type inkling2Visit struct {
	layer, cacheSlot int
	pass             int // -1 outside the recurrent core
}

func inkling2LayoutFromGGUF(meta map[string]any) (inkling2Layout, error) {
	var c inkling2Layout
	if meta["general.architecture"] != inkling2Architecture {
		return c, fmt.Errorf("nlp: expected %s GGUF", inkling2Architecture)
	}
	const prefix = inkling2Architecture + "."
	for _, field := range []struct {
		name string
		dst  *int
	}{
		{"context_length", &c.context}, {"embedding_length", &c.dim}, {"block_count", &c.layers},
		{"vocab_size", &c.paddedVocab}, {"vocab_size_unpadded", &c.vocab}, {"expert_count", &c.experts},
		{"loop.start", &c.coreStart}, {"loop.end", &c.coreEnd}, {"loop.count", &c.passes}, {"loop.gate_rank", &c.gateRank},
		{"attn_res.block_size", &c.residualBlock}, {"shortconv.l_cache", &c.convTaps},
		{"attention.sliding_window", &c.window}, {"attention.relative_length", &c.relativeDim},
		{"attention.relative_extent", &c.relativeExtent}, {"attention.log_scale_floor", &c.logFloor},
	} {
		value, err := metaPositiveInt(meta, prefix+field.name)
		if err != nil {
			return c, err
		}
		*field.dst = value
	}
	if varying, _ := meta[prefix+"loop.varying"].(bool); varying {
		return c, fmt.Errorf("nlp: %s requires a fixed loop count", inkling2Architecture)
	}
	const maxVisits = 512
	if c.layers > maxVisits || c.coreStart >= c.coreEnd || c.coreEnd > c.layers || c.passes < 2 ||
		c.coreStart%c.residualBlock != 0 || c.coreEnd%c.residualBlock != 0 ||
		c.passes-1 > (maxVisits-c.layers)/(c.coreEnd-c.coreStart) || c.convTaps < 2 || c.convTaps > 64 || c.vocab > c.paddedVocab {
		return c, fmt.Errorf("nlp: invalid %s loop or vocabulary geometry", inkling2Architecture)
	}
	for _, field := range []struct {
		name string
		dst  *float32
		def  float64
		zero bool
	}{
		{"attention.layer_norm_rms_epsilon", &c.eps, math.NaN(), false},
		{"attention.qk_clip", &c.qkClip, math.NaN(), false}, {"attention.relative_clip", &c.relativeClip, math.NaN(), false},
		{"attention.log_scale_alpha", &c.logAlpha, math.NaN(), true},
		{"activation.situ_beta", &c.situBeta, math.NaN(), false}, {"activation.situ_linear_beta", &c.situLinearBeta, math.NaN(), false},
		{"expert_weights_scale", &c.expertScale, 1, false}, {"final_logit_softcapping", &c.cap, 0, true},
	} {
		value := float32(metaFloat(meta, prefix+field.name, field.def))
		if !(value >= 0) || value > math.MaxFloat32 || value == 0 && !field.zero {
			return c, fmt.Errorf("nlp: invalid %s%s = %g", prefix, field.name, value)
		}
		*field.dst = value
	}
	heads, err := metaIntVec(meta, prefix+"attention.head_count", c.layers)
	if err != nil {
		return c, err
	}
	kvHeads, err := metaIntVec(meta, prefix+"attention.head_count_kv", c.layers)
	if err != nil {
		return c, err
	}
	hidden, err := metaIntVec(meta, prefix+"expert_feed_forward_length", c.layers)
	if err != nil {
		return c, err
	}
	topK, err := metaIntVec(meta, prefix+"expert_used_count", c.layers)
	if err != nil {
		return c, err
	}
	headDim, err := metaPositiveInt(meta, prefix+"attention.key_length")
	if err != nil {
		return c, err
	}
	slidingHeadDim, err := metaOptionalPositiveInt(meta, prefix+"attention.key_length_swa", headDim)
	if err != nil {
		return c, err
	}
	for _, field := range []struct {
		name string
		dim  int
	}{{"attention.value_length", headDim}, {"attention.value_length_swa", slidingHeadDim}} {
		dim, err := metaOptionalPositiveInt(meta, prefix+field.name, field.dim)
		if err != nil {
			return c, err
		}
		if dim != field.dim {
			return c, fmt.Errorf("nlp: %s%s = %d, want the key width %d", prefix, field.name, dim, field.dim)
		}
	}
	pattern, ok := meta[prefix+"attention.sliding_window_pattern"].([]any)
	if !ok || len(pattern) != c.layers {
		return c, fmt.Errorf("nlp: %s requires one sliding-window flag per weight layer", inkling2Architecture)
	}
	c.physical = make([]inkling2LayerLayout, c.layers)
	for i, flag := range pattern {
		sliding, ok := flag.(bool)
		if !ok || heads[i] < 1 || kvHeads[i] < 1 || heads[i]%kvHeads[i] != 0 || hidden[i] < 1 || topK[i] < 1 || topK[i] > c.experts {
			return c, fmt.Errorf("nlp: invalid %s weight layer %d geometry", inkling2Architecture, i)
		}
		layer := inkling2LayerLayout{heads: heads[i], kvHeads: kvHeads[i], headDim: headDim, hidden: hidden[i], topK: topK[i], relativeRows: c.relativeExtent}
		if sliding {
			layer.headDim, layer.window, layer.relativeRows = slidingHeadDim, c.window, c.window
		}
		c.physical[i] = layer
	}

	core := c.coreEnd - c.coreStart
	c.visits = make([]inkling2Visit, 0, c.layers+(c.passes-1)*core)
	for layer := 0; layer < c.coreStart; layer++ {
		c.visits = append(c.visits, inkling2Visit{layer, layer, -1})
	}
	for pass := range c.passes {
		for layer := c.coreStart; layer < c.coreEnd; layer++ {
			slot := layer
			if pass > 0 {
				slot = c.layers + (pass-1)*core + layer - c.coreStart
			}
			c.visits = append(c.visits, inkling2Visit{layer, slot, pass})
		}
	}
	for layer := c.coreEnd; layer < c.layers; layer++ {
		c.visits = append(c.visits, inkling2Visit{layer, layer, -1})
	}
	return c, nil
}
