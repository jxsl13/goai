package nlp

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// chainCandidate and referenceChain restate llama.cpp's stages
// (src/llama-sampler.cpp, b13171) on a sorted candidate list.
type chainCandidate struct {
	id   int
	z, p float64
}

func referenceSoftmax(list []chainCandidate) {
	slices.SortStableFunc(list, func(a, b chainCandidate) int { return cmp.Compare(b.z, a.z) })
	var sum float64
	for i := range list {
		list[i].p = math.Exp(list[i].z - list[0].z)
		sum += list[i].p
	}
	for i := range list {
		list[i].p /= sum
	}
}

func referenceChain(s Sampler, stages []SamplerStage, logits []float64, history []int, xtc bool) map[int]float64 {
	var list []chainCandidate
	for id, z := range logits {
		list = append(list, chainCandidate{id: id, z: z})
	}
	entropy := func() (h float64) {
		for _, c := range list {
			h -= c.p * math.Log(c.p)
		}
		return h
	}
	for _, stage := range stages {
		referenceSoftmax(list)
		switch stage {
		case StagePenalties:
			for i := range list {
				n := 0
				for _, id := range history {
					if id == list[i].id {
						n++
					}
				}
				if n == 0 {
					continue
				}
				if list[i].z <= 0 {
					list[i].z *= s.RepeatPenalty
				} else {
					list[i].z /= s.RepeatPenalty
				}
				list[i].z -= float64(n)*s.FreqPenalty + s.PresencePenalty
			}
		case StageTopNSigma:
			var mean, variance float64
			for _, c := range list {
				mean += c.z / float64(len(list))
			}
			for _, c := range list {
				variance += (c.z - mean) * (c.z - mean) / float64(len(list))
			}
			cut := list[0].z - s.TopNSigma*math.Sqrt(variance)
			list = slices.DeleteFunc(list, func(c chainCandidate) bool { return c.z < cut })
		case StageTopK:
			list = list[:min(s.TopK, len(list))]
		case StageTypical:
			h := entropy()
			slices.SortStableFunc(list, func(a, b chainCandidate) int {
				return cmp.Compare(math.Abs(-math.Log(a.p)-h), math.Abs(-math.Log(b.p)-h))
			})
			var sum float64
			for i, c := range list {
				if sum += c.p; sum > s.Typical {
					list = list[:i+1]
					break
				}
			}
		case StageTopP:
			var sum float64
			for i, c := range list {
				if sum += c.p; sum >= s.TopP {
					list = list[:i+1]
					break
				}
			}
		case StageMinP:
			cut := list[0].z + math.Log(s.MinP)
			list = slices.DeleteFunc(list, func(c chainCandidate) bool { return c.z < cut })
		case StageXTC:
			last := 0
			for i, c := range list {
				if c.p >= s.XTCThreshold {
					last = i
				}
			}
			if xtc {
				list = list[last:]
			}
		case StageTemperature:
			t := s.Temperature
			if s.DynaTempRange > 0 && len(list) > 1 {
				low := max(0, t-s.DynaTempRange)
				t = low + (s.Temperature+s.DynaTempRange-low)*math.Pow(entropy()/math.Log(float64(len(list))), s.DynaTempExp)
			}
			if t <= 0 {
				list = list[:1]
				break
			}
			for i := range list {
				list[i].z /= t
			}
		}
	}
	referenceSoftmax(list)
	out := map[int]float64{}
	for _, c := range list {
		out[c.id] = c.p
	}
	return out
}

func chainFixture(rng *rand.Rand, n int) []float64 {
	logits := make([]float64, n)
	for i := range logits {
		logits[i] = 2 * rng.NormFloat64()
	}
	return logits
}

func fullChainSampler(temperature float64, extra ...SamplerOption) *Sampler {
	return NewSampler(7, append([]SamplerOption{
		WithTemperature(temperature), WithTopNSigma(2.2), WithTopK(30), WithTypical(0.9), WithTopP(0.85), WithMinP(0.08),
		WithRepeatPenalty(1.3), WithFrequencyPenalty(0.2), WithPresencePenalty(0.1), WithXTC(1), WithXTCThreshold(0.1),
	}, extra...)...)
}

func compareChain(t *testing.T, name string, got map[int]float64, want map[int]float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: kept %d tokens, llama.cpp's rules keep %d", name, len(got), len(want))
	}
	for id, p := range want {
		if q, ok := got[id]; !ok || math.Abs(q-p) > 1e-9 {
			t.Fatalf("%s: token %d has probability %v, want %v", name, id, q, p)
		}
	}
}

func (c *SamplerChain) distribution(logits []float64, history []int) map[int]float64 {
	out := map[int]float64{}
	for i, p := range c.filter(logits, history) {
		out[c.live[i]] = p
	}
	return out
}

// TestSamplerChainMatchesLlamaCpp runs random orders, with stages missing or
// repeated, against a restatement of llama.cpp's rules.
func TestSamplerChainMatchesLlamaCpp(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	all := slices.DeleteFunc(DefaultSamplerStages(), func(s SamplerStage) bool { return s == StageDRY })
	for round := range 3000 {
		stages := make([]SamplerStage, rng.IntN(9))
		for i := range stages {
			stages[i] = all[rng.IntN(len(all))]
		}
		var extra []SamplerOption
		if round%3 == 0 {
			extra = append(extra, WithDynamicTemperature(0.5, 1.4))
		}
		s := fullChainSampler([]float64{0, 0.6, 1.7}[rng.IntN(3)], extra...)
		if round%5 == 0 {
			s.XTCProbability = 1e-300 // the stage runs but never fires
		}
		logits, history := chainFixture(rng, 200), []int{3, 5, 5, 199}
		c := &SamplerChain{Sampler: s, Stages: stages}
		compareChain(t, string(stagesName(stages)), c.distribution(logits, history), referenceChain(*s, stages, logits, history, s.XTCProbability == 1))
	}
}

func stagesName(stages []SamplerStage) (name []byte) {
	for _, s := range stages {
		name = append(append(name, s...), ';')
	}
	return name
}

// TestSamplerChainPlain checks which orders use a plain Sampler, and that it
// draws the same tokens as the chain would.
func TestSamplerChainPlain(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, c := range []struct {
		sequence string
		s        *Sampler
		plain    bool
	}{
		{"edskypmxt", fullChainSampler(0.7), true},
		{"edskypmxt", fullChainSampler(0.7, WithDynamicTemperature(0.4, 1)), true},
		{"kpt", fullChainSampler(0.7), true},
		{"kp", fullChainSampler(0.7), true},
		{"", fullChainSampler(0.7), true},
		{"etskpmx", fullChainSampler(0.7), true},
		{"tskpmx", fullChainSampler(0.7), true},
		{"tky", fullChainSampler(0.7), false},
		{"tk", fullChainSampler(0.7, WithDynamicTemperature(0.4, 1)), false},
		{"te", fullChainSampler(0.7), false},
		{"td", fullChainSampler(0.7, WithDRY(1)), false},
		{"tdk", fullChainSampler(0.7), true}, // DRY is off
		{"pk", fullChainSampler(0.7), false},
		{"kk", fullChainSampler(0.7), false},
		{"ktp", fullChainSampler(0.7), false},
		{"kte", fullChainSampler(0.7), false},
		{"kptt", fullChainSampler(0.7), false},
		{"tk", fullChainSampler(0), true},
		{"kpmt", fullChainSampler(0), true},
		{"kyt", fullChainSampler(0), false},
		{"xt", fullChainSampler(0), false},
		{"edkt", fullChainSampler(0, WithDynamicTemperature(0.4, 1)), false},
		{"ekt", fullChainSampler(0.7, WithPenaltyWindow(2), WithRepeatPenalty(9)), true},
		{"dkpt", fullChainSampler(0.7, WithDRY(1), WithDRYBreakers(4)), true},
	} {
		stages, err := ParseSamplerSequence(c.sequence)
		if err != nil {
			t.Fatal(err)
		}
		before := *c.s
		got := NewSamplerChain(c.s, stages)
		plain, ok := got.(*Sampler)
		if ok != c.plain {
			t.Errorf("%q: plain sampler %v, want %v", c.sequence, ok, c.plain)
			continue
		}
		if c.s.Temperature != before.Temperature || c.s.TopK != before.TopK || c.s.TemperatureLast != before.TemperatureLast {
			t.Errorf("%q changed the caller's sampler", c.sequence)
		}
		if !ok {
			continue
		}
		settings := *c.s
		plain.rng, settings.rng = rand.New(rand.NewPCG(9, 9)), rand.New(rand.NewPCG(9, 9))
		chain := &SamplerChain{Sampler: &settings, Stages: stages}
		history := []int{8, 4, 9, 11, 4, 9, 11, 4, 9}
		for step := range 400 {
			logits := chainFixture(rng, 5000)
			if a, b := plain.SampleWithHistory(logits, history), chain.SampleWithHistory(logits, history); a != b {
				t.Fatalf("%q step %d: the plain sampler drew %d, the chain %d", c.sequence, step, a, b)
			}
		}
	}
}

// TestSamplerChainAdaptiveP follows llama.cpp's update rule step by step.
func TestSamplerChainAdaptiveP(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	const target, decay = 0.35, 0.8
	s := NewSampler(11, WithTopK(20))
	c, ok := NewSamplerChain(s, []SamplerStage{StageAdaptiveP, StageTopK}, WithAdaptiveP(target, decay)).(*SamplerChain)
	if !ok {
		t.Fatal("adaptive_p did not select a chain")
	}
	uniform := NewSampler(11)
	weighted, weight := target/(1-decay), 1/(1-decay)
	for step := range 4000 {
		logits := chainFixture(rng, 300)
		probs := referenceChain(*s, []SamplerStage{StageTopK}, logits, nil, false)
		adapted := min(max(2*target-weighted/weight, 0), 1)
		ids := make([]int, 0, len(probs))
		for id := range probs {
			ids = append(ids, id)
		}
		slices.Sort(ids)
		var total float64
		next := make([]float64, len(ids))
		for i, id := range ids {
			d := math.Abs(probs[id]-adapted) / 0.3
			next[i] = math.Exp(5 - 10*d*d/(1+d))
			total += next[i]
		}
		u, want := uniform.DrawUniform()*total, ids[len(ids)-1]
		for i, p := range next {
			if u -= p; u <= 0 {
				want = ids[i]
				break
			}
		}
		if got := c.Sample(logits); got != want {
			t.Fatalf("step %d: drew %d, want %d", step, got, want)
		}
		weighted, weight = probs[want]+decay*weighted, 1+decay*weight
	}
	c.Reset()
	if c.weighted != target/(1-c.decay) || c.weight != 1/(1-c.decay) {
		t.Error("Reset kept the average")
	}
	if _, plain := NewSamplerChain(s, []SamplerStage{StageTopK, StageAdaptiveP}).(*Sampler); !plain {
		t.Error("a disabled adaptive_p kept the slower chain")
	}
}

func TestSamplerChainMaskedLogits(t *testing.T) {
	inf := math.Inf(-1)
	c := NewSamplerChain(NewSampler(1, WithTopK(2), WithTopP(0.9)), []SamplerStage{StageTopP, StageTopK})
	for range 50 {
		if id := c.Sample([]float64{inf, 1, inf, 1.2, inf}); id != 1 && id != 3 {
			t.Fatalf("drew masked token %d", id)
		}
	}
	if id := c.Sample([]float64{inf, inf}); id != 0 {
		t.Errorf("all tokens masked: %d", id)
	}
	if id := c.Sample(nil); id != 0 {
		t.Errorf("no logits: %d", id)
	}
}

func TestParseSamplerStages(t *testing.T) {
	got, err := ParseSamplerStages("Top-K", "topp", "nucleus", "typ", "temp", "min_p", "topnsigma", "top-n-sigma", "adaptive-p", "XTC")
	want := []SamplerStage{StageTopK, StageTopP, StageTopP, StageTypical, StageTemperature, StageMinP, StageTopNSigma, StageTopNSigma, StageAdaptiveP, StageXTC}
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("%v %v, want %v", got, err, want)
	}
	for _, bad := range []string{"", "topq"} {
		if _, err := ParseSamplerStages("top_k", bad); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
	if got, err := ParseSamplerSequence("edskypmxt"); err != nil || !slices.Equal(got, DefaultSamplerStages()) {
		t.Errorf("default sequence: %v %v", got, err)
	}
	if got, err := ParseSamplerSequence("ia"); err != nil || !slices.Equal(got, []SamplerStage{StageInfill, StageAdaptiveP}) {
		t.Errorf("infill and adaptive_p letters: %v %v", got, err)
	}
	if _, err := ParseSamplerSequence("kq"); err == nil {
		t.Error("accepted the letter q")
	}
	for _, bad := range [][2]float64{{1.1, 0.5}, {0.5, 1}, {0.5, -0.1}, {math.NaN(), 0.5}, {0.5, math.NaN()}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("WithAdaptiveP(%v) did not panic", bad)
				}
			}()
			WithAdaptiveP(bad[0], bad[1])
		}()
	}
}
