package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

const (
	phiRotaryChannels = "phi3.rope.dimension_count"
	phiRotaryGain     = "phi3.rope.scaling.attn_factor"
	phiRotaryContext  = "phi3.rope.scaling.original_context_length"
	phiRotaryShort    = "rope_factors_short.weight"
	phiRotaryLong     = "rope_factors_long.weight"
)

// llamaRotary selects a rotary profile using the allocated per-sequence context.
type llamaRotary struct {
	OriginalContext int
	Short, Long     backend.RoPEProfile
}

// RoPE returns the query or key rotary parameters at the given token offset.
func (c LlamaConfig) RoPE(heads, pos int) backend.RoPEAttrs {
	a := backend.RoPEAttrs{Base: c.RopeBase, PosScale: c.RopeScale, Heads: heads, PosOffset: pos}
	if y := c.YaRN; y != nil {
		a.PosScale = 0
		a.YaRNScale, a.YaRNOrigCtx = y.Factor, float64(y.OrigCtx)
		a.YaRNBetaFast, a.YaRNBetaSlow = y.BetaFast, y.BetaSlow
	}
	if r := c.rotary; r != nil {
		a.Profile = &r.Short
		if r.OriginalContext > 0 && c.Ctx > r.OriginalContext {
			a.Profile = &r.Long
		}
	}
	return a
}

func phi3Rotary(meta map[string]any, headDim int, load func(string) (*tensor.Tensor, error)) (*llamaRotary, error) {
	channels, err := metaOptionalPositiveInt(meta, phiRotaryChannels, headDim)
	if err != nil {
		return nil, err
	}
	if channels < 2 || channels > headDim || channels%2 != 0 {
		return nil, fmt.Errorf("nlp: Phi-3 GGUF rotary dimension %d is invalid for head dimension %d", channels, headDim)
	}
	gain := 1.0
	if _, ok := meta[phiRotaryGain]; ok {
		gain = metaFloat(meta, phiRotaryGain, math.NaN())
		if !(gain > 0) || math.IsInf(gain, 0) {
			return nil, fmt.Errorf("nlp: Phi-3 GGUF rotary gain %g is invalid", gain)
		}
	}
	originalCtx, err := metaOptionalPositiveInt(meta, phiRotaryContext, 0)
	if err != nil {
		return nil, err
	}
	r := &llamaRotary{OriginalContext: originalCtx}
	for _, spec := range []struct {
		name string
		dst  *backend.RoPEProfile
	}{{phiRotaryShort, &r.Short}, {phiRotaryLong, &r.Long}} {
		*spec.dst = backend.RoPEProfile{Channels: channels, Gain: gain}
		t, err := load(spec.name)
		if err != nil {
			return nil, fmt.Errorf("nlp: Phi-3 GGUF %s: %w", spec.name, err)
		}
		if t == nil {
			continue
		}
		if t.Ndim() != 1 || t.Shape()[0] != channels/2 {
			return nil, fmt.Errorf("nlp: Phi-3 GGUF %s shape %v, want [%d]", spec.name, t.Shape(), channels/2)
		}
		spec.dst.Factors = make([]float64, channels/2)
		for i := range spec.dst.Factors {
			factor := t.AtF64(i)
			if !(factor > 0) || math.IsInf(factor, 0) {
				return nil, fmt.Errorf("nlp: Phi-3 GGUF %s factor %d is invalid: %g", spec.name, i, factor)
			}
			spec.dst.Factors[i] = factor
		}
	}
	if r.OriginalContext == 0 {
		if len(r.Short.Factors)+len(r.Long.Factors) != 0 {
			return nil, fmt.Errorf("nlp: Phi-3 GGUF LongRoPE factors require %s", phiRotaryContext)
		}
	}
	if channels == headDim && gain == 1 && len(r.Short.Factors)+len(r.Long.Factors) == 0 {
		return nil, nil
	}
	// The profiled rotation has no linear position scaling on every backend,
	// so a file asking for both is refused rather than half-applied.
	if scale, err := ggufLinearRopeScale("phi3", meta); err != nil {
		return nil, err
	} else if scale != 0 {
		return nil, fmt.Errorf("nlp: Phi-3 GGUF rotary profile with linear scaling factor %g is not supported", scale)
	}
	if kind, _ := meta["phi3.rope.scaling.type"].(string); kind == "yarn" {
		return nil, fmt.Errorf("nlp: Phi-3 GGUF rotary profile with YaRN scaling is not supported")
	}
	return r, nil
}
