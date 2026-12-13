package backend

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/tensor"
)

// RoPEProfile describes split-half rotation within a prefix of each head.
// Factors divide individual inverse frequencies. Gain scales the rotated pairs.
// A nil Factors slice and zero Gain use unit coefficients.
type RoPEProfile struct {
	Channels int       // even number of leading channels to rotate per head
	Factors  []float64 // positive inverse-frequency divisors, one per pair
	Gain     float64   // positive multiplier for the rotated channels
}

// Frequencies validates the profile and returns its effective inverse frequencies and gain.
func (p RoPEProfile) Frequencies(headDim int, base float64) ([]float64, float64, error) {
	if p.Channels < 2 || p.Channels > headDim || p.Channels%2 != 0 {
		return nil, 0, fmt.Errorf("backend: invalid rotary dimension %d for head dimension %d", p.Channels, headDim)
	}
	if len(p.Factors) != 0 && len(p.Factors) != p.Channels/2 {
		return nil, 0, fmt.Errorf("backend: rotary factor count %d, want %d", len(p.Factors), p.Channels/2)
	}
	inv, _ := RoPEFreqs(p.Channels, RoPEAttrs{Base: base})
	for i, factor := range p.Factors {
		if !(factor > 0) || math.IsInf(factor, 0) {
			return nil, 0, fmt.Errorf("backend: invalid rotary frequency factor %g", factor)
		}
		inv[i] /= factor
	}
	gain := p.Gain
	if gain == 0 {
		gain = 1
	}
	if !(gain > 0) || math.IsInf(gain, 0) {
		return nil, 0, fmt.Errorf("backend: invalid rotary gain %g", gain)
	}
	return inv, gain, nil
}

// RoPEFreqs returns the per-pair effective inverse frequencies for the RoPE op
// and its VJP, together with the position divisor posDiv. For each pair index
// i∈[0,hd/2) the base inverse frequency is θ_i = a.Base^(−2i/hd). The angle
// applied at row p is (p/posDiv)·inv[i]. Defaults are filled via
// RoPEAttrs.WithDefaults, so an empty RoPEAttrs gives plain RoPE (base 10000).
//
// Two optional context-extension schemes reshape these:
//
//   - Linear Position Interpolation (Chen et al. 2023, §R64): PosScale s≥1
//     divides the position uniformly (posDiv=s), leaving inv=θ.
//   - YaRN "NTK-by-parts" (Peng et al. 2023, §R66): YaRNScale s>1 folds the
//     interpolation into per-dimension frequencies via a ramp and sets posDiv=1.
//     High-frequency pairs (short wavelength ≪ original context) are EXTRAPOLATED
//     (θ_i kept); low-frequency pairs (wavelength ≥ context) are INTERPOLATED
//     (θ_i/s); a linear ramp blends the band between. YaRNOrigCtx L (original
//     trained length), YaRNBetaFast (default 32) and YaRNBetaSlow (default 1) set
//     the ramp bounds.
//
// YaRN takes precedence when both are set. This is the single source of truth the
// forward kernel and the backward VJP share, so they cannot disagree.
func RoPEFreqs(hd int, a RoPEAttrs) (inv []float64, posDiv float64) {
	a = a.WithDefaults()
	base := a.Base
	half := hd / 2
	inv = make([]float64, half)
	for i := range half {
		inv[i] = math.Pow(base, -float64(2*i)/float64(hd))
	}

	if s := a.YaRNScale; s > 1 {
		L := a.YaRNOrigCtx
		low, high := yarnCorrectionRange(a.YaRNBetaFast, a.YaRNBetaSlow, hd, base, L)
		//perfscan:ignore PS5001 one-time freq-table setup (hd/2 iters), YaRN-only; divide-in-loop win ~0
		for i := range half {
			gamma := (float64(i) - low) / (high - low) // linear ramp
			//perfscan:ignore PS3077,PS3082 tiny YaRN-only freq-setup clamp, not a hot kernel
			gamma = math.Max(0, math.Min(1, gamma))
			// γ=0 (small i, high freq) → extrapolate θ_i; γ=1 (large i, low freq)
			// → interpolate θ_i/s; blend linearly in between.
			//perfscan:ignore PS6012 FMA bit-exactness correctness lint, not a throughput win
			inv[i] = (1-gamma)*inv[i] + gamma*(inv[i]/s)
		}
		return inv, 1
	}

	posDiv = a.PosScale
	if posDiv <= 0 {
		posDiv = 1
	}
	return inv, posDiv
}

// yarnCorrectionDim inverts "rot full rotations over context L" to a RoPE pair
// index (Peng et al. 2023 §3.2): hd·ln(L/(2π·rot)) / (2·ln base).
func yarnCorrectionDim(rot float64, hd int, base, L float64) float64 {
	return float64(hd) * math.Log(L/(rot*2*math.Pi)) / (2 * math.Log(base))
}

// yarnCorrectionRange returns the [low,high] pair-index band over which the YaRN
// ramp transitions from extrapolation to interpolation. betaFast bounds the
// high-frequency end and betaSlow the low-frequency end. YaRN clamps the
// upper correction bound to hd−1, which can extend beyond the last pair.
func yarnCorrectionRange(betaFast, betaSlow float64, hd int, base, L float64) (low, high float64) {
	low = math.Floor(yarnCorrectionDim(betaFast, hd, base, L))
	high = math.Ceil(yarnCorrectionDim(betaSlow, hd, base, L))
	if low < 0 {
		low = 0
	}
	if maxDim := float64(hd - 1); high > maxDim {
		high = maxDim
	}
	if high-low < 0.001 {
		high = low + 0.001
	}
	return low, high
}

// XPosScales returns the per-pair xPos magnitude bases ζ_i for i∈[0,hd/2) — the
// length-extrapolatable scaling of Sun et al. 2022 (§R125), ζ_i=(i/(hd/2)+γ)/(1+γ)
// with γ from a.XPosGamma (default 0.4). The RoPE forward/VJP multiply pair i at
// position n by ζ_i^(+n) for queries and ζ_i^(−n) for keys (a.XPosDownscale), so
// the score gains an exponential ζ^(n−m) decay in the relative distance. The
// rotation angles are unchanged — with a.XPos false these scales are unused and the
// op is plain RoPE. (The paper form uses the raw position n; torchscale's
// scale_base=512 divisor and midpoint recentering are numerical variants, omitted.)
func XPosScales(hd int, a RoPEAttrs) []float64 {
	a = a.WithDefaults()
	half := hd / 2
	gamma := a.XPosGamma
	zeta := make([]float64, half)
	for i := range half {
		zeta[i] = (float64(i)/float64(half) + gamma) / (1 + gamma)
	}
	return zeta
}

// YaRNAttnScale returns the YaRN attention temperature factor m_scale =
// 0.1·ln(s)+1 for scale s>1 (else 1), Peng et al. 2023 §3.3 (§R66). Multiply the
// queries and keys (or the attention logits) by this so the softmax temperature
// matches the extended context — the RoPE frequency reshaping alone does not
// include it.
func YaRNAttnScale(scale float64) float64 {
	if scale <= 1 {
		return 1
	}
	return 0.1*math.Log(scale) + 1
}

func hasRoPEProfile(attrs Attrs) bool {
	a, ok := attrs.(RoPEAttrs)
	return ok && a.Profile != nil
}

// The profiled CPU and reference kernels share split-half semantics. GPU-resident
// decoders handle the same profile when recording their rotary kernels.
func profileRoPEContext(ctx *Context, op Op, dtype tensor.Dtype) (*Context, error) {
	switch ctx.Backend.Name() {
	case CPU, CPUQ8K, Ref:
		if _, ok := ctx.Backend.Kernel(op, dtype); ok {
			return ctx, nil
		}
	}
	for _, name := range [...]Name{CPU, Ref} {
		if b := ctx.routeDestination(name, op, dtype); b != nil {
			return ctx.WithBackend(b), nil
		}
	}
	return nil, fmt.Errorf("backend: no profiled rotary kernel for %v", dtype)
}
