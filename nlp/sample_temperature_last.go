package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/sampling"
)

// Temperature-last sampling follows llama.cpp's default sampler chain
// (penalties; dry; top_n_sigma; top_k; typ_p; top_p; min_p; xtc;
// temperature): the truncation filters see the model's own distribution and
// the temperature only reshapes the survivors. Hugging Face, and Sampler by
// default, scale first, so top-p and min-p then cut the scaled distribution.
// The two orders keep the same top-k and top-nσ sets but different top-p,
// typical and min-p sets: at temperature T, scaling first keeps a token at
// min-p m when p ≥ m^T·p_max instead of p ≥ m·p_max.

// WithTemperatureLast applies the temperature after the truncation filters,
// as llama.cpp and llama-server do by default.
//
// In plain terms: top-k, top-p and min-p decide which words are allowed using
// the model's own confidence, and only then does the temperature make the
// choice among them bolder or safer. With the default order the temperature
// also changes which words are allowed.
//
// Professional: filters run on softmax(logits) in llama.cpp's order (top-nσ,
// top-k, typical, top-p, min-p, then epsilon and eta), XTC follows on the draw,
// and the survivors are rescaled to p_i^(1/T), renormalized. The draw consumes
// the same random numbers as the default order.
func WithTemperatureLast() SamplerOption { return func(s *Sampler) { s.TemperatureLast = true } }

// WithDynamicTemperature enables llama.cpp's entropy-scaled temperature
// (dynatemp). Each step the temperature is
//
//	T_min + (T_max − T_min) · (H / log n)^exponent
//
// with T_min = max(0, Temperature − delta), T_max = Temperature + delta, H the
// entropy of the n tokens that survive the filters, in nats. A confident step
// (low entropy) samples cooler, an uncertain one hotter. It implies
// [WithTemperatureLast]. delta must be ≥ 0 (0 disables it) and exponent > 0;
// llama.cpp's default exponent is 1.
func WithDynamicTemperature(delta, exponent float64) SamplerOption {
	if !(delta >= 0) || math.IsInf(delta, 1) || !(exponent > 0) || math.IsInf(exponent, 1) {
		panic(fmt.Sprintf("nlp: WithDynamicTemperature(%v, %v) needs a finite range ≥ 0 and a finite exponent > 0", delta, exponent))
	}
	return func(s *Sampler) { s.DynaTempRange, s.DynaTempExp = delta, exponent }
}

func (s *Sampler) temperatureLast() bool { return s.TemperatureLast || s.DynaTempRange > 0 }

// filterUntempered writes the filtered distribution at temperature 1 into dst
// in llama.cpp's filter order. When it can, it lists in list every index that
// may be nonzero and returns their count; otherwise it returns -1.
func (s *Sampler) filterUntempered(dst, logits []float64, list *[smallTopKLimit]int) int {
	typical := s.Typical > 0 && s.Typical < 1
	inner := Sampler{Temperature: 1, TopK: s.TopK, TopNSigma: s.TopNSigma}
	if !typical {
		inner.TopP = s.TopP // the small top-k path cuts the nucleus on its k candidates
	}
	if n, ok := inner.fillSmallTopKInto(dst, logits, list); ok && !typical && s.Epsilon == 0 && s.Eta == 0 {
		if s.MinP > 0 {
			minPListed(dst, list[:n], s.MinP)
		}
		return n
	} else if !ok {
		inner.fillProbabilities(dst, logits)
		if typical {
			typicalTruncate(dst, s.Typical)
		}
		if s.TopP > 0 && s.TopP < 1 {
			nucleusTopP(dst, s.TopP)
		}
	} else if typical {
		typicalTruncate(dst, s.Typical)
		if s.TopP > 0 && s.TopP < 1 {
			nucleusTopP(dst, s.TopP)
		}
	}
	if s.MinP > 0 && len(dst) > 0 {
		top := sampling.Argmax(dst)
		truncateAboveKeeping(dst, s.MinP*dst[top], top)
	}
	if s.Epsilon > 0 {
		truncateAbove(dst, s.Epsilon)
	}
	if s.Eta > 0 {
		var h float64
		for _, p := range dst {
			if p > 0 {
				h -= p * math.Log(p)
			}
		}
		truncateAbove(dst, math.Min(s.Eta, math.Sqrt(s.Eta)*math.Exp(-h)))
	}
	return -1
}

// minPListed is min-p over the listed entries, which hold all of probs' mass:
// it keeps the first peak and every entry ≥ minP·peak, then renormalizes.
func minPListed(probs []float64, listed []int, minP float64) {
	top := -1
	for _, i := range listed {
		if probs[i] > 0 && (top < 0 || probs[i] > probs[top] || probs[i] == probs[top] && i < top) {
			top = i
		}
	}
	if top < 0 {
		return
	}
	floor := minP * probs[top]
	var sum float64
	for _, i := range listed {
		if probs[i] < floor && i != top {
			probs[i] = 0
		}
		sum += probs[i]
	}
	inv := 1 / sum
	for _, i := range listed {
		probs[i] *= inv
	}
}

// temper rescales a temperature-1 distribution to the sampler's (possibly
// dynamic) temperature: p_i ← p_i^(1/T), renormalized. That equals the
// softmax of the surviving logits divided by T. listed, when not nil, holds
// every index that may be nonzero.
func (s *Sampler) temper(probs []float64, listed []int) {
	if len(probs) == 0 {
		return
	}
	var buffer [smallTopKLimit]int
	if listed == nil {
		// Find the survivors once; fall back to whole-vocabulary passes when
		// there are too many to list.
		listed = buffer[:0]
		for i, p := range probs {
			if p > 0 {
				if len(listed) == cap(listed) {
					listed = nil
					break
				}
				listed = append(listed, i)
			}
		}
	}
	if listed == nil {
		s.temperAll(probs)
		return
	}
	t := s.Temperature
	if s.DynaTempRange > 0 {
		t = s.dynamicTemperatureListed(probs, listed)
	}
	top := -1
	for _, i := range listed {
		if probs[i] > 0 && (top < 0 || probs[i] > probs[top] || probs[i] == probs[top] && i < top) {
			top = i
		}
	}
	if t == 1 || top < 0 {
		return
	}
	if !(t > 0) {
		clear(probs)
		probs[top] = 1
		return
	}
	peak, inv := probs[top], 1/t
	var sum float64
	for _, i := range listed {
		if probs[i] > 0 {
			probs[i] = math.Pow(probs[i]/peak, inv)
			sum += probs[i]
		}
	}
	scale := 1 / sum
	for _, i := range listed {
		probs[i] *= scale
	}
}

// temperAll is temper over the whole vocabulary.
func (s *Sampler) temperAll(probs []float64) {
	t := s.Temperature
	if s.DynaTempRange > 0 {
		t = s.dynamicTemperature(probs)
	}
	if t == 1 {
		return
	}
	top := sampling.Argmax(probs)
	if !(t > 0) {
		clear(probs)
		probs[top] = 1
		return
	}
	peak, inv := probs[top], 1/t
	var sum float64
	for i, p := range probs {
		if p > 0 {
			probs[i] = math.Pow(p/peak, inv)
			sum += probs[i]
		}
	}
	scale := 1 / sum
	for i := range probs {
		probs[i] *= scale
	}
}

// dynamicTemperatureListed is dynamicTemperature over the listed entries.
func (s *Sampler) dynamicTemperatureListed(probs []float64, listed []int) float64 {
	n := 0
	var h float64
	for _, i := range listed {
		if p := probs[i]; p > 0 {
			n++
			h -= p * math.Log(p)
		}
	}
	return s.temperatureFromEntropy(h, n)
}

// dynamicTemperature is llama.cpp's temp_ext: the survivors' entropy,
// normalized by its maximum log n, mapped into [T−δ, T+δ].
func (s *Sampler) dynamicTemperature(probs []float64) float64 {
	n := 0
	var h float64
	for _, p := range probs {
		if p > 0 {
			n++
			h -= p * math.Log(p)
		}
	}
	return s.temperatureFromEntropy(h, n)
}

// temperatureFromEntropy maps the survivors' entropy h (nats) over n tokens
// into the dynamic temperature range.
func (s *Sampler) temperatureFromEntropy(h float64, n int) float64 {
	if n <= 1 {
		return 1 // one survivor: any temperature leaves it alone
	}
	exponent := s.DynaTempExp
	if exponent <= 0 {
		exponent = 1
	}
	lo, hi := max(0, s.Temperature-s.DynaTempRange), s.Temperature+s.DynaTempRange
	return lo + (hi-lo)*math.Pow(h/math.Log(float64(n)), exponent)
}

// listedPrefix returns list[:n], or nil when n < 0 (the survivors are unknown).
func listedPrefix(list *[smallTopKLimit]int, n int) []int {
	if n < 0 {
		return nil
	}
	return list[:n]
}
