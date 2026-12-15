package nlp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// llamaChain is an independent transcription of llama.cpp's sampler chain
// (src/llama-sampler.cpp, b13171) for top-k, typical, top-p, min-p and
// (dynamic) temperature, with min_keep 1. It works on sorted logits as
// llama.cpp does and returns the distribution the final draw uses.
func llamaChain(logits []float64, temp, dynaRange, dynaExp float64, topK int, typical, topP, minP float64) []float64 {
	type cand struct {
		id    int
		logit float64
		p     float64
	}
	cur := make([]cand, len(logits))
	for i, l := range logits {
		cur[i] = cand{id: i, logit: l}
	}
	softmax := func() {
		slices.SortStableFunc(cur, func(a, b cand) int {
			if a.logit > b.logit {
				return -1
			}
			if a.logit < b.logit {
				return 1
			}
			return 0
		})
		var sum float64
		for i := range cur {
			cur[i].p = math.Exp(cur[i].logit - cur[0].logit)
			sum += cur[i].p
		}
		for i := range cur {
			cur[i].p /= sum
		}
	}
	if topK > 0 && topK < len(cur) {
		softmax()
		cur = cur[:topK]
	}
	if typical > 0 && typical < 1 {
		softmax()
		var h float64
		for _, c := range cur {
			h -= c.p * math.Log(c.p)
		}
		order := make([]int, len(cur))
		for i := range order {
			order[i] = i
		}
		shifted := func(i int) float64 { return math.Abs(-math.Log(cur[i].p) - h) }
		slices.SortStableFunc(order, func(a, b int) int {
			if shifted(a) < shifted(b) {
				return -1
			}
			if shifted(a) > shifted(b) {
				return 1
			}
			return 0
		})
		last, cum := len(order), 0.0
		for i, idx := range order {
			cum += cur[idx].p
			if cum > typical {
				last = i + 1
				break
			}
		}
		kept := make([]cand, 0, last)
		for _, idx := range order[:last] {
			kept = append(kept, cur[idx])
		}
		cur = kept
	}
	if topP > 0 && topP < 1 {
		softmax()
		cum := 0.0
		for i, c := range cur {
			cum += c.p
			if cum >= topP {
				cur = cur[:i+1]
				break
			}
		}
	}
	if minP > 0 {
		softmax()
		floor := cur[0].logit + math.Log(minP)
		kept := cur[:0]
		for _, c := range cur {
			if c.logit >= floor {
				kept = append(kept, c)
			}
		}
		cur = kept
	}
	t := temp
	if dynaRange > 0 && len(cur) > 1 {
		softmax()
		var h float64
		for _, c := range cur {
			if c.p > 0 {
				h -= c.p * math.Log(c.p)
			}
		}
		lo, hi := math.Max(0, temp-dynaRange), temp+dynaRange
		t = lo + (hi-lo)*math.Pow(h/math.Log(float64(len(cur))), dynaExp)
	}
	for i := range cur {
		cur[i].logit /= t
	}
	softmax()
	out := make([]float64, len(logits))
	for _, c := range cur {
		out[c.id] = c.p
	}
	return out
}

// TestTemperatureLastMatchesLlamaChain compares Dist with temperature last
// against the llama.cpp transcription over random logits and settings,
// including llama-server's defaults (top-k 40, top-p 0.95, min-p 0.05).
func TestTemperatureLastMatchesLlamaChain(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 9))
	type setting struct {
		temp, dyna, dynaExp float64
		topK                int
		typical, topP, minP float64
	}
	settings := []setting{
		{0.8, 0, 1, 40, 0, 0.95, 0.05}, // llama-server defaults
		{1.5, 0, 1, 0, 0, 0.9, 0},
		{0.5, 0, 1, 0, 0, 0, 0.1},
		{1.2, 0, 1, 0, 0.7, 0, 0},
		{0.7, 0, 1, 100, 0.9, 0.8, 0.02},
		{1.3, 0, 1, 40, 0.5, 0.6, 0},   // typical before top-p on the small top-k path
		{1, 0.5, 1, 40, 0, 0.95, 0.05}, // dynatemp
		{0.8, 0.8, 2, 0, 0, 0, 0.05},
		{2, 0, 1, 5000, 0, 0, 0}, // top-k past the small-k fast path
	}
	for _, vocab := range []int{300, 6000} {
		for si, st := range settings {
			for trial := range 5 {
				logits := make([]float64, vocab)
				for i := range logits {
					logits[i] = rng.NormFloat64() * 3
				}
				s := NewSampler(1, WithTemperature(st.temp), WithTopK(st.topK), WithTypical(st.typical),
					WithTopP(st.topP), WithMinP(st.minP), WithTemperatureLast())
				if st.dyna > 0 {
					WithDynamicTemperature(st.dyna, st.dynaExp)(s)
				}
				got := s.Dist(logits)
				want := llamaChain(logits, st.temp, st.dyna, st.dynaExp, st.topK, st.typical, st.topP, st.minP)
				for i := range want {
					if math.Abs(got[i]-want[i]) > 1e-12 {
						t.Fatalf("vocab %d setting %d trial %d: token %d p=%.15g, llama.cpp %.15g", vocab, si, trial, i, got[i], want[i])
					}
				}
			}
		}
	}
}

// TestTemperatureLastSampleDrawsFromDist checks that Sample's temperature-last
// draw follows the same distribution as Dist: with the same seed, many draws
// land on tokens Dist gives positive probability, with matching frequencies.
func TestTemperatureLastSampleDrawsFromDist(t *testing.T) {
	logits := []float64{4, 3.5, 3, 1, 0.5, -1, -2}
	s := NewSampler(7, WithTemperature(1.6), WithTopP(0.9), WithMinP(0.1), WithTemperatureLast())
	want := s.Dist(logits)
	counts := make([]float64, len(logits))
	const draws = 200000
	for range draws {
		counts[s.Sample(logits)]++
	}
	for i := range want {
		if got := counts[i] / draws; math.Abs(got-want[i]) > 0.005 || (want[i] == 0) != (got == 0) {
			t.Errorf("token %d drawn %.4f of the time, Dist %.4f", i, got, want[i])
		}
	}
}

// TestTemperatureOrderDiffers shows the two orders keep different min-p sets:
// at T = 2, scaling first keeps tokens down to p ≥ m²·p_max.
func TestTemperatureOrderDiffers(t *testing.T) {
	logits := []float64{0, math.Log(0.2), math.Log(0.05), math.Log(0.005)} // p ∝ 1, 0.2, 0.05, 0.005
	first := NewSampler(1, WithTemperature(2), WithMinP(0.1)).Dist(logits)
	last := NewSampler(1, WithTemperature(2), WithMinP(0.1), WithTemperatureLast()).Dist(logits)
	kept := func(d []float64) string {
		var ids []int
		for i, p := range d {
			if p > 0 {
				ids = append(ids, i)
			}
		}
		return fmt.Sprint(ids)
	}
	if kept(first) != "[0 1 2]" || kept(last) != "[0 1]" {
		t.Errorf("temperature first keeps %s, last keeps %s", kept(first), kept(last))
	}
}

// TestTemperatureLastXTCBeforeTemperature checks that XTC sees the model's
// own probabilities, as in llama.cpp's chain: with p ∝ 0.5, 0.3, 0.1, 0.1 and
// threshold 0.2, XTC removes only the top token. Scaled first at T = 4, all
// four tokens would clear 0.2 and XTC would remove the first three.
func TestTemperatureLastXTCBeforeTemperature(t *testing.T) {
	logits := []float64{math.Log(0.5), math.Log(0.3), math.Log(0.1), math.Log(0.1)}
	s := NewSampler(5, WithTemperature(4), WithXTC(1), WithXTCThreshold(0.2), WithTemperatureLast())
	counts := make([]int, len(logits))
	for range 4000 {
		counts[s.Sample(logits)]++
	}
	if counts[0] != 0 || counts[1] == 0 || counts[2] == 0 {
		t.Errorf("draw counts %v: XTC must drop only token 0", counts)
	}
}
