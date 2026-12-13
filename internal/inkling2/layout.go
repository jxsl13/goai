// Package inkling2 reads the shared GGUF layout and physical weights for
// the CPU and device-resident decoders.
package inkling2

import (
	"fmt"
	"math"
)

// Architecture is the GGUF identifier for the fixed-pass Inkling model.
const Architecture = "inkling2_loop"

// Layout contains the model geometry and its per-token layer visit order.
type Layout struct {
	Context, Dim, Layers, ResidualBlock, ConvTaps int
	Vocab, PaddedVocab, Experts                   int
	CoreStart, CoreEnd, Passes, GateRank          int
	Window, RelativeDim, RelativeExtent, LogFloor int
	Eps, QKClip, RelativeClip, LogAlpha           float32
	SituBeta, SituLinearBeta, ExpertScale, Cap    float32
	Physical                                      []LayerLayout
	Visits                                        []Visit
}

// LayerLayout holds dimensions for one physical weight layer.
type LayerLayout struct {
	Heads, KVHeads, HeadDim, Hidden, TopK int
	Window, RelativeRows                  int
}

// Visit pairs a physical layer with one independent KV and convolution slot.
type Visit struct {
	Layer, CacheSlot int
	Pass             int // -1 outside the recurrent core
}

// ParseLayout validates GGUF metadata and enumerates the fixed loop passes.
func ParseLayout(meta map[string]any) (Layout, error) {
	var c Layout
	if meta["general.architecture"] != Architecture {
		return c, fmt.Errorf("nlp: expected %s GGUF", Architecture)
	}
	const prefix = Architecture + "."
	for _, field := range []struct {
		name string
		dst  *int
	}{
		{"context_length", &c.Context}, {"embedding_length", &c.Dim}, {"block_count", &c.Layers},
		{"vocab_size", &c.PaddedVocab}, {"vocab_size_unpadded", &c.Vocab}, {"expert_count", &c.Experts},
		{"loop.start", &c.CoreStart}, {"loop.end", &c.CoreEnd}, {"loop.count", &c.Passes}, {"loop.gate_rank", &c.GateRank},
		{"attn_res.block_size", &c.ResidualBlock}, {"shortconv.l_cache", &c.ConvTaps},
		{"attention.sliding_window", &c.Window}, {"attention.relative_length", &c.RelativeDim},
		{"attention.relative_extent", &c.RelativeExtent}, {"attention.log_scale_floor", &c.LogFloor},
	} {
		value, err := metaPositiveInt(meta, prefix+field.name)
		if err != nil {
			return c, err
		}
		*field.dst = value
	}
	if varying, _ := meta[prefix+"loop.varying"].(bool); varying {
		return c, fmt.Errorf("nlp: %s requires a fixed loop count", Architecture)
	}
	const maxVisits = 512
	if c.Layers > maxVisits || c.CoreStart >= c.CoreEnd || c.CoreEnd > c.Layers || c.Passes < 2 ||
		c.CoreStart%c.ResidualBlock != 0 || c.CoreEnd%c.ResidualBlock != 0 ||
		c.Passes-1 > (maxVisits-c.Layers)/(c.CoreEnd-c.CoreStart) || c.ConvTaps < 2 || c.ConvTaps > 64 || c.Vocab > c.PaddedVocab {
		return c, fmt.Errorf("nlp: invalid %s loop or vocabulary geometry", Architecture)
	}
	for _, field := range []struct {
		name string
		dst  *float32
		def  float64
		zero bool
	}{
		{"attention.layer_norm_rms_epsilon", &c.Eps, math.NaN(), false},
		{"attention.qk_clip", &c.QKClip, math.NaN(), false}, {"attention.relative_clip", &c.RelativeClip, math.NaN(), false},
		{"attention.log_scale_alpha", &c.LogAlpha, math.NaN(), true},
		{"activation.situ_beta", &c.SituBeta, math.NaN(), false}, {"activation.situ_linear_beta", &c.SituLinearBeta, math.NaN(), false},
		{"expert_weights_scale", &c.ExpertScale, 1, false}, {"final_logit_softcapping", &c.Cap, 0, true},
	} {
		value := float32(metaFloat(meta, prefix+field.name, field.def))
		if !(value >= 0) || value > math.MaxFloat32 || value == 0 && !field.zero {
			return c, fmt.Errorf("nlp: invalid %s%s = %g", prefix, field.name, value)
		}
		*field.dst = value
	}
	heads, err := metaIntVec(meta, prefix+"attention.head_count", c.Layers)
	if err != nil {
		return c, err
	}
	kvHeads, err := metaIntVec(meta, prefix+"attention.head_count_kv", c.Layers)
	if err != nil {
		return c, err
	}
	hidden, err := metaIntVec(meta, prefix+"expert_feed_forward_length", c.Layers)
	if err != nil {
		return c, err
	}
	topK, err := metaIntVec(meta, prefix+"expert_used_count", c.Layers)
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
	if !ok || len(pattern) != c.Layers {
		return c, fmt.Errorf("nlp: %s requires one sliding-window flag per weight layer", Architecture)
	}
	c.Physical = make([]LayerLayout, c.Layers)
	for i, flag := range pattern {
		sliding, ok := flag.(bool)
		if !ok || heads[i] < 1 || kvHeads[i] < 1 || heads[i]%kvHeads[i] != 0 || hidden[i] < 1 || topK[i] < 1 || topK[i] > c.Experts {
			return c, fmt.Errorf("nlp: invalid %s weight layer %d geometry", Architecture, i)
		}
		layer := LayerLayout{Heads: heads[i], KVHeads: kvHeads[i], HeadDim: headDim, Hidden: hidden[i], TopK: topK[i], RelativeRows: c.RelativeExtent}
		if sliding {
			layer.HeadDim, layer.Window, layer.RelativeRows = slidingHeadDim, c.Window, c.Window
		}
		c.Physical[i] = layer
	}

	core := c.CoreEnd - c.CoreStart
	c.Visits = make([]Visit, 0, c.Layers+(c.Passes-1)*core)
	for layer := 0; layer < c.CoreStart; layer++ {
		c.Visits = append(c.Visits, Visit{layer, layer, -1})
	}
	for pass := range c.Passes {
		for layer := c.CoreStart; layer < c.CoreEnd; layer++ {
			slot := layer
			if pass > 0 {
				slot = c.Layers + (pass-1)*core + layer - c.CoreStart
			}
			c.Visits = append(c.Visits, Visit{layer, slot, pass})
		}
	}
	for layer := c.CoreEnd; layer < c.Layers; layer++ {
		c.Visits = append(c.Visits, Visit{layer, layer, -1})
	}
	return c, nil
}

func positiveInt(value any, key string) (int, error) {
	var n uint64
	switch v := value.(type) {
	case uint32:
		n = uint64(v)
	case uint64:
		n = v
	case int32:
		if v > 0 {
			n = uint64(v)
		}
	case int64:
		if v > 0 {
			n = uint64(v)
		}
	}
	if n == 0 || n > math.MaxInt {
		return 0, fmt.Errorf("nlp: Inkling 2 GGUF %s = %v, want a positive integer", key, value)
	}
	return int(n), nil
}

func metaPositiveInt(meta map[string]any, key string) (int, error) {
	return positiveInt(meta[key], key)
}

func metaOptionalPositiveInt(meta map[string]any, key string, def int) (int, error) {
	if _, present := meta[key]; !present {
		return def, nil
	}
	return metaPositiveInt(meta, key)
}

func metaIntVec(meta map[string]any, key string, layers int) ([]int, error) {
	out := make([]int, layers)
	if arr, ok := meta[key].([]any); ok {
		if len(arr) != layers {
			return nil, fmt.Errorf("nlp: Inkling 2 GGUF %s has %d values, want %d", key, len(arr), layers)
		}
		for i, value := range arr {
			n, err := positiveInt(value, key)
			if err != nil {
				return nil, err
			}
			out[i] = n
		}
	} else {
		n, err := metaPositiveInt(meta, key)
		if err != nil {
			return nil, err
		}
		for i := range out {
			out[i] = n
		}
	}
	return out, nil
}

func metaFloat(meta map[string]any, key string, def float64) float64 {
	switch v := meta[key].(type) {
	case float32:
		return float64(v)
	case float64:
		return v
	default:
		return def
	}
}
