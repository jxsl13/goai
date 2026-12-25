package nlp

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// referenceInfill restates llama_sampler_infill_apply (src/llama-sampler.cpp,
// b13171) pair by pair. It returns the tokens that stay, with the model's
// probabilities, which are what llama.cpp draws from.
func referenceInfill(logits []float64, texts []string, ends []int) map[int]float64 {
	var list []chainCandidate
	for id, z := range logits {
		list = append(list, chainCandidate{id: id, z: z})
	}
	referenceSoftmax(list)
	end := func(c chainCandidate) bool { return slices.Contains(ends, c.id) }
	result := func(list []chainCandidate) map[int]float64 {
		for i := range list {
			list[i].z = logits[list[i].id]
		}
		referenceSoftmax(list)
		out := map[int]float64{}
		for _, c := range list {
			out[c.id] = c.p
		}
		return out
	}
	var text, eog float64
	for _, c := range list {
		if end(c) {
			eog += c.p
		} else {
			text += c.p
		}
	}
	if 3*eog*float64(len(list)) > text {
		return result(slices.DeleteFunc(list, func(c chainCandidate) bool { return !end(c) }))
	}
	for i := range list {
		for j := range list {
			if math.IsInf(list[i].z, -1) {
				break
			}
			if i == j || math.IsInf(list[j].z, -1) {
				continue
			}
			if a := texts[list[i].id]; a != "" && strings.HasPrefix(texts[list[j].id], a) {
				to, from := i, j
				if list[j].p > list[i].p {
					to, from = j, i
				}
				list[to].p += list[from].p
				list[from].p, list[from].z = 0, math.Inf(-1)
			}
		}
	}
	threshold := 0.2
	for range 2 {
		list = slices.DeleteFunc(list, func(c chainCandidate) bool { return c.p < threshold && !end(c) })
		var sum float64
		n := 0
		for _, c := range list {
			sum += c.p
			if !end(c) {
				n++
			}
		}
		if n == 0 {
			best := ends[0]
			for _, id := range ends {
				if logits[id] > logits[best] {
					best = id
				}
			}
			return map[int]float64{best: 1}
		}
		for i := range list {
			list[i].p /= sum
		}
		threshold = 1 / float64(n+1)
	}
	return result(list)
}

// TestInfillMatchesLlamaCpp compares random vocabularies with many common
// prefixes, and checks that every outcome of the stage occurs.
func TestInfillMatchesLlamaCpp(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	var ended, single, several int
	for range 20000 {
		n := 3 + rng.IntN(12)
		texts := make([]string, n)
		for i := range texts {
			for range rng.IntN(5) {
				texts[i] += string(rune('a' + rng.IntN(2)))
			}
		}
		logits := chainFixture(rng, n)
		ends := []int{0, 1}
		drop := 14 * rng.Float64()
		logits[0] -= drop
		logits[1] -= drop
		c := &SamplerChain{Sampler: NewSampler(1), Stages: []SamplerStage{StageInfill}}
		WithInfill(func(id int) string { return texts[id] }, ends...)(c)
		want := referenceInfill(logits, texts, ends)
		compareChain(t, strings.Join(texts, ","), c.distribution(logits, nil), want)
		text := 0
		for id := range want {
			if id > 1 {
				text++
			}
		}
		switch text {
		case 0:
			ended++
		case 1:
			single++
		default:
			several++
		}
	}
	if min(ended, single, several) < 100 {
		t.Errorf("outcomes: %d ended, %d with one token, %d with several", ended, single, several)
	}
}

// TestInfillEnd checks the token picked if no text is likely enough: an end
// token, even if an earlier stage dropped it, unless the caller masked it.
func TestInfillEnd(t *testing.T) {
	texts := strings.Split("a b c d e f g h", " ")
	logits := []float64{0, 0.1, 0, 0, 0, 0, -20, -19}
	stages := []SamplerStage{StageTopK, StageInfill}
	c := NewSamplerChain(NewSampler(1, WithTopK(6)), stages, WithInfill(func(id int) string { return texts[id] }, 6, 7))
	if got := c.Sample(logits); got != 7 {
		t.Errorf("drew %d, want the more likely end token 7", got)
	}
	logits[6], logits[7] = math.Inf(-1), math.Inf(-1)
	if got := c.Sample(logits); got != 1 {
		t.Errorf("drew %d with masked end tokens, want the most likely token 1", got)
	}
	if _, ok := NewSamplerChain(NewSampler(1, WithTopK(6)), stages).(*Sampler); !ok {
		t.Error("the stage runs without WithInfill")
	}
}

// BenchmarkInfillFullVocabulary covers a request that lists infill without a
// filter before it.
func BenchmarkInfillFullVocabulary(b *testing.B) {
	rng := rand.New(rand.NewPCG(7, 8))
	texts := make([]string, 0, 150000)
	seen := map[string]bool{}
	for len(texts) < cap(texts) {
		text := ""
		for range 1 + rng.IntN(8) {
			text += string(rune('a' + rng.IntN(26)))
		}
		if !seen[text] {
			seen[text] = true
			texts = append(texts, text)
		}
	}
	logits := chainFixture(rng, len(texts))
	logits[0] = -60
	c := NewSamplerChain(NewSampler(1), []SamplerStage{StageInfill}, WithInfill(func(id int) string { return texts[id] }, 0))
	for b.Loop() {
		c.Sample(logits)
	}
}
