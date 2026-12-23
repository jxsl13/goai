package nlp

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// llamaMirostat transcribes llama.cpp's temperature → mirostat(_v2) chain
// (llama-sampler.cpp) over a token-data array, in float64.
type llamaMirostat struct {
	version       int
	tau, eta, mu  float64
	temp          float64
	rng           *rand.Rand
	nVocab, mTopM int
}

type llamaTokenData struct {
	id       int
	logit, p float64
}

func llamaSoftmax(cur []llamaTokenData) {
	slices.SortStableFunc(cur, func(a, b llamaTokenData) int {
		switch {
		case a.logit > b.logit:
			return -1
		case a.logit < b.logit:
			return 1
		}
		return 0
	})
	peak := cur[0].logit
	var sum float64
	for i := range cur {
		cur[i].p = math.Exp(cur[i].logit - peak)
		sum += cur[i].p
	}
	for i := range cur {
		cur[i].p /= sum
	}
}

func (l *llamaMirostat) sample(logits []float64) int {
	cur := make([]llamaTokenData, len(logits))
	for i, v := range logits {
		cur[i] = llamaTokenData{id: i, logit: v}
	}
	// llama_sampler_temp_impl
	if l.temp <= 0 {
		maxI := 0
		for i := 1; i < len(cur); i++ {
			if cur[i].logit > cur[maxI].logit {
				cur[maxI].logit = math.Inf(-1)
				maxI = i
			} else {
				cur[i].logit = math.Inf(-1)
			}
		}
	} else {
		for i := range cur {
			cur[i].logit /= l.temp
		}
	}
	llamaSoftmax(cur)
	if l.version == 1 {
		var sumTB, sumTT float64
		for i := 0; i < l.mTopM-1 && i < len(cur)-1; i++ {
			t := math.Log(float64(i+2) / float64(i+1))
			b := math.Log(cur[i].p / cur[i+1].p)
			sumTB += t * b
			sumTT += t * t
		}
		s := sumTB / sumTT
		eps := s - 1
		k := math.Pow(eps*math.Pow(2, l.mu)/(1-math.Pow(float64(l.nVocab), -eps)), 1/s)
		kk := 1
		if k >= 1 {
			kk = int(min(k, float64(len(cur))))
		}
		cur = cur[:kk] // llama_sampler_top_k_impl on the sorted array
	} else {
		size := len(cur)
		for i, c := range cur {
			if -math.Log2(c.p) > l.mu {
				size = i
				break
			}
		}
		cur = cur[:max(size, 1)]
	}
	// softmax again: renormalize the survivors
	var sum float64
	for _, c := range cur {
		sum += c.p
	}
	for i := range cur {
		cur[i].p /= sum
	}
	u := l.rng.Float64()
	idx := len(cur) - 1
	var cumulative float64
	for i, c := range cur {
		cumulative += c.p
		if u <= cumulative {
			idx = i
			break
		}
	}
	l.mu -= l.eta * (-math.Log2(cur[idx].p) - l.tau)
	return cur[idx].id
}

// TestMirostatMatchesLlamaChain checks WithLlamaMirostat against the
// transcription token by token, comparing μ after every step.
func TestMirostatMatchesLlamaChain(t *testing.T) {
	src := rand.New(rand.NewPCG(11, 4))
	for _, vocab := range []int{50, 3000} {
		for _, version := range []int{1, 2} {
			for _, temp := range []float64{0.6, 1, 1.4, 0} {
				const seed, tau, eta = 7, 4.0, 0.2
				m := NewMirostat(seed, WithMirostatTau(tau), WithMirostatEta(eta), WithLlamaMirostat(version, temp))
				ref := &llamaMirostat{version: version, tau: tau, eta: eta, mu: 2 * tau, temp: temp,
					rng: rand.New(rand.NewPCG(seed, 0x5a3d)), nVocab: vocab, mTopM: 100}
				logits := make([]float64, vocab)
				for step := range 150 {
					// Zipf-like logits in a random token order.
					perm := src.Perm(vocab)
					for rank, id := range perm {
						logits[id] = -1.1*math.Log(float64(rank+1)) + 0.3*src.NormFloat64()
					}
					want := ref.sample(logits)
					got := m.Sample(logits)
					if got != want || math.Abs(m.Mu-ref.mu) > 1e-9 {
						t.Fatalf("vocab %d v%d T=%g step %d: token %d μ %.12g, llama.cpp %d μ %.12g",
							vocab, version, temp, step, got, m.Mu, want, ref.mu)
					}
				}
			}
		}
	}
}

// TestMirostatLlamaTargetsSurprise checks that both versions steer the
// observed surprise toward τ on a fixed Zipf distribution.
func TestMirostatLlamaTargetsSurprise(t *testing.T) {
	const vocab, tau = 2000, 3.0
	logits := make([]float64, vocab)
	for i := range logits {
		logits[i] = -1.2 * math.Log(float64(i+1))
	}
	for _, version := range []int{1, 2} {
		m := NewMirostat(5, WithMirostatTau(tau), WithLlamaMirostat(version, 1))
		var total float64
		const steps = 4000
		for range steps {
			before := m.Mu
			m.Sample(logits)
			// μ −= η(s − τ) ⇒ s = τ + (before − after)/η
			total += tau + (before-m.Mu)/m.Eta
		}
		if mean := total / steps; math.Abs(mean-tau) > 0.15 {
			t.Errorf("version %d: mean surprise %.3f bits, want about %g", version, mean, tau)
		}
	}
}
