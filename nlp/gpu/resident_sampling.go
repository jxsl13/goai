package gpu

import (
	"math"

	"github.com/jxsl13/goai/nlp"
)

type adjustedTopKIntoer interface {
	AdjustedTopKRowInto(row, n int, counts []int32, biasIDs []uint32, bias []float32, repetition, frequency, presence float64, indices []int32, values []float64) (bool, error)
}

type residentMinPIntoer interface {
	MinPInto(n int, temperature, minP float64, indices []int32, values []float32) (int, error)
}

type residentTopPIntoer interface {
	TopPInto(n int, temperature, topP float64, indices []int32, values []float32) (int, float64, float64, error)
}

const residentSamplingCapacity = 1024

// residentSampler keeps only candidate scores and optional history counts on
// the sampling side of the buffer boundary. The host sampler owns the draw.
type residentSampler struct {
	sampler     *nlp.Sampler
	adjusted    adjustedTopKIntoer
	minP        residentMinPIntoer
	topP        residentTopPIntoer
	counts      []int32
	vocab, size int
	indices     [residentSamplingCapacity]int32
	raw         [residentSamplingCapacity]float32
	values      [residentSamplingCapacity]float64
}

func newResidentSampler(s nlp.TokenSampler, logits buffer, vocab int, prompt []int) *residentSampler {
	sp, ok := s.(*nlp.Sampler)
	if !ok || sp == nil || vocab <= 0 || deviceTopKSamplingDisabled() {
		return nil
	}
	invT := 1 / sp.Temperature
	if math.IsNaN(sp.Temperature) || math.IsInf(sp.Temperature, 0) || sp.Temperature > 0 && math.IsInf(invT, 0) {
		return nil
	}

	if samplerUsesHistory(sp) && sp.DRYMultiplier <= 0 && sp.TopNSigma <= 0 && sp.TopK > 0 && sp.TopK < residentSamplingCapacity {
		if adjusted, ok := logits.(adjustedTopKIntoer); ok && finiteSamplingPenalty(sp) {
			plan := &residentSampler{sampler: sp, adjusted: adjusted, vocab: vocab, size: min(sp.TopK+1, vocab), counts: make([]int32, vocab)}
			if n := sp.PenaltyLastN; n > 0 && n < len(prompt) {
				prompt = prompt[len(prompt)-n:]
			}
			for _, token := range prompt {
				if uint(token) < uint(vocab) {
					plan.counts[token]++
				}
			}
			return plan
		}
	}
	if _, n := fastTopPSampler(sp, vocab); n > 0 {
		if top, ok := logits.(residentTopPIntoer); ok {
			return &residentSampler{sampler: sp, topP: top, vocab: vocab, size: min(residentSamplingCapacity, vocab)}
		}
	}
	if sp.Temperature > 0 && sp.TopK <= 0 && (sp.TopP <= 0 || sp.TopP == 1) && sp.MinP > 0 && sp.MinP < 1 &&
		(sp.Typical == 0 || sp.Typical == 1) && sp.Epsilon == 0 && sp.Eta == 0 && sp.TopNSigma <= 0 && sp.XTCProbability == 0 && !samplerUsesHistory(sp) &&
		!temperatureOrderMatters(sp) {
		if minp, ok := logits.(residentMinPIntoer); ok {
			return &residentSampler{sampler: sp, minP: minp, vocab: vocab, size: min(residentSamplingCapacity, vocab)}
		}
	}
	return nil
}

func finiteSamplingPenalty(s *nlp.Sampler) bool {
	return !math.IsNaN(s.RepeatPenalty) && !math.IsInf(s.RepeatPenalty, 0) &&
		!math.IsNaN(s.FreqPenalty) && !math.IsInf(s.FreqPenalty, 0) &&
		!math.IsNaN(s.PresencePenalty) && !math.IsInf(s.PresencePenalty, 0)
}

// selectAdjustedTopK checks the cutoff without advancing the sampler.
func selectAdjustedTopK(sp *nlp.Sampler, top adjustedTopKIntoer, row int, counts []int32, biasIDs []uint32, bias []float32, ids []int32, values []float64) (bool, error) {
	if sp == nil {
		return top.AdjustedTopKRowInto(row, len(counts), counts, biasIDs, bias, 1, 0, 0, ids[:1], values[:1])
	}
	if sp.Temperature <= 0 {
		ids, values = ids[:1], values[:1]
	}
	ok, err := top.AdjustedTopKRowInto(row, len(counts), counts, biasIDs, bias, sp.RepeatPenalty, sp.FreqPenalty, sp.PresencePenalty, ids, values)
	return err == nil && ok && (sp.Temperature <= 0 || completeTopK(sp, values, len(counts))), err
}

func sampleAdjustedTopK(sp *nlp.Sampler, ids []int32, values []float64) int {
	// The resident heap already breaks greedy ties in token-ID order.
	if sp == nil || sp.Temperature <= 0 {
		return int(ids[0])
	}
	sortTopKCandidatesByIndex(ids, values)
	return int(ids[sp.Sample(values)])
}

func (r *residentSampler) sample() (int, bool, error) {
	sp := r.sampler
	indices, raw, values := r.indices[:r.size], r.raw[:r.size], r.values[:r.size]
	switch {
	case r.adjusted != nil:
		if ok, err := selectAdjustedTopK(sp, r.adjusted, 0, r.counts, nil, nil, indices, values); !ok {
			return 0, false, err
		}
		return sampleAdjustedTopK(sp, indices, values), true, nil
	case r.minP != nil:
		n, err := r.minP.MinPInto(r.vocab, sp.Temperature, sp.MinP, indices, raw)
		if err != nil || n == 0 {
			return 0, false, err
		}
		for i, v := range raw[:n] {
			values[i] = float64(v)
		}
		return int(indices[sp.Sample(values[:n])]), true, nil
	default:
		n, peak, sum, err := r.topP.TopPInto(r.vocab, sp.Temperature, sp.TopP, indices, raw)
		if err != nil || n == 0 {
			return 0, false, err
		}
		for i, v := range raw[:n] {
			values[i] = float64(v)
		}
		token, ok := sp.SampleTopPFromCandidates(values[:n], indices[:n], peak, sum)
		return token, ok, nil
	}
}

func (r *residentSampler) advance(history []int) {
	if r.counts == nil {
		return
	}
	last := history[len(history)-1]
	if uint(last) < uint(len(r.counts)) {
		r.counts[last]++
	}
	if n := r.sampler.PenaltyLastN; n > 0 && n < len(history) {
		oldest := history[len(history)-n-1]
		if uint(oldest) < uint(len(r.counts)) {
			r.counts[oldest]--
		}
	}
}
