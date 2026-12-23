package gpu

import (
	"math"
	"slices"
	"sort"
	"time"

	"github.com/jxsl13/goai/nlp"
)

// DecodeTiming is one observed decode step at a given active width and total
// number of resident KV tokens across those sequences.
type DecodeTiming struct {
	// Streams is the number of active decode sequences.
	Streams int
	// KVTokens counts the live cache entries across these sequences.
	KVTokens int
	// Step is the median time for one decode iteration.
	Step time.Duration
	// Estimated identifies points filled in by the fitted cost model.
	Estimated bool
}

// Calibration contains the model-specific measurements used to build a plan.
type Calibration struct {
	// Provisional reports that the probe observed contention or timing drift.
	Provisional bool
	// Duration is the elapsed calibration time.
	Duration time.Duration
	// GPUUtilizationBefore and GPUUtilizationAfter are the percentage readings
	// around the timing grid, or -1 if unavailable.
	GPUUtilizationBefore, GPUUtilizationAfter int
	// Decode measures the step cost at different widths and cache lengths.
	Decode []DecodeTiming
	// Prompt measures standalone and mixed prefill iterations.
	Prompt []PromptTiming
	// WeightCache compares matched prefill with and without cached expansion.
	WeightCache *WeightCacheTiming
	// Speculation compares matched batches with speculation off and on.
	Speculation []SpeculationTiming
}

// PromptTiming measures prefill alone or prompt rows mixed into an iteration.
type PromptTiming struct {
	// Rows counts the prompt tokens processed in one iteration.
	Rows int
	// Active counts the decoding streams in a mixed iteration.
	Active int
	// Prefill is the time to process the rows without concurrent decoding.
	Prefill time.Duration
	// Mixed is the duration of the entire mixed prompt and decode iteration.
	Mixed time.Duration
}

// WeightCacheTiming compares matched warm prefill with and without expansion.
type WeightCacheTiming struct {
	// Bytes is the measured resident size of the expanded weights.
	Bytes int64
	// Uncached is the prefill duration with the weight cache disabled.
	Uncached time.Duration
	// Cached is the warm prefill duration with the weight cache enabled.
	Cached time.Duration
}

// SpeculationTiming compares ordinary and adaptive decoding for a fixed width.
type SpeculationTiming struct {
	// Streams is the number of concurrent requests.
	Streams int
	// Proposed is the number of tokens proposed by the adaptive draft path.
	Proposed int
	// Ordinary is the decode duration with speculative decoding disabled.
	Ordinary time.Duration
	// Adaptive is the decode duration with adaptive prompt lookup.
	Adaptive time.Duration
	// MatchesOutput reports equal output lengths and identical generated token IDs.
	MatchesOutput bool
}

type decodeAnchor struct {
	streams int
	nanos   float64
}

// DecodeCost represents T(n) + gamma*S. The anchors contain T(n), independent
// of the context length at which each anchor was measured.
type DecodeCost struct {
	anchors       []decodeAnchor
	weightAtWidth func(int) float64
	weightNanos   float64
	stateNanos    float64
	kvTokenNanos  float64
}

func sortedMedian(samples []float64) float64 {
	slices.Sort(samples)
	mid := len(samples) / 2
	if len(samples)%2 == 0 {
		return (samples[mid-1] + samples[mid]) / 2
	}
	return samples[mid]
}

type routedDecodeWeights struct {
	bytes, largestExpert int64
	experts, topK        int
}

func (m *ModelMemory) addRoutedDecodeWeights(moe *nlp.QuantMoE) {
	bank := routedDecodeWeights{experts: len(moe.Experts), topK: moe.TopK}
	for _, expert := range moe.Experts {
		bytes := int64(len(expert.Gate.Weight)) + int64(len(expert.Up.Weight)) + int64(len(expert.Down.Weight))
		bank.bytes += bytes
		bank.largestExpert = max(bank.largestExpert, bytes)
	}
	if bank.largestExpert > 0 && bank.topK > 0 && bank.topK <= bank.experts {
		m.routedWeights = append(m.routedWeights, bank)
	}
}

// RoutedDecode reports whether the decoder reads selected expert weights.
func (m ModelMemory) RoutedDecode() bool {
	return len(m.routedWeights) > 0
}

func (m ModelMemory) decodeWeightBytes(streams int) int64 {
	if !m.RoutedDecode() {
		return max(m.Weights, m.MetalWeights)
	}
	// Count every resident non-expert tensor. At each routed layer, assume
	// distinct experts across streams until the layer's bank is exhausted.
	// Host-routed experts still read unified memory. Include their banks
	// before subtracting weights skipped by top-k selection.
	bytes := m.MetalWeights + m.HostExpertBytes
	for _, bank := range m.routedWeights {
		active := bank.experts
		if streams <= bank.experts/bank.topK {
			active = max(1, streams) * bank.topK
		}
		if bank.largestExpert <= (bank.bytes-1)/int64(active) {
			bytes -= bank.bytes - int64(active)*bank.largestExpert
		}
	}
	return max(0, bytes)
}

// DecodeCost fits observed steps using the model's estimated decode traffic
// and cache bytes at the supplied bandwidth in bytes per second.
func (m ModelMemory) DecodeCost(measured []DecodeTiming, bandwidth float64, q8 bool) DecodeCost {
	nanosPerByte := float64(time.Second) / bandwidth
	cost := DecodeCost{
		weightNanos:  float64(m.decodeWeightBytes(1)) * nanosPerByte,
		kvTokenNanos: float64(m.KVBytes(q8)) * nanosPerByte,
	}
	// Each independent recurrent slot reads its previous state and writes
	// the next one, regardless of context length or KV quantization.
	if m.Batchable {
		cost.stateNanos = 2 * float64(m.StatePerStream) * nanosPerByte
	}
	if m.RoutedDecode() {
		cost.weightAtWidth = func(streams int) float64 {
			return float64(m.decodeWeightBytes(streams)) * nanosPerByte
		}
	}
	return cost.fit(measured)
}

// FitDecodeCost estimates decode time from measured steps and bandwidth defaults.
func FitDecodeCost(measured []DecodeTiming, weightNanos, kvTokenNanos float64) DecodeCost {
	return (DecodeCost{weightNanos: weightNanos, kvTokenNanos: kvTokenNanos}).fit(measured)
}

func (cost DecodeCost) fit(measured []DecodeTiming) DecodeCost {
	cost.anchors = nil
	buckets := make(map[int]map[int][]float64)
	for _, sample := range measured {
		if sample.Estimated || sample.Streams < 1 || sample.KVTokens < 0 || sample.Step <= 0 {
			continue
		}
		if buckets[sample.Streams] == nil {
			buckets[sample.Streams] = make(map[int][]float64)
		}
		buckets[sample.Streams][sample.KVTokens] = append(
			buckets[sample.Streams][sample.KVTokens], float64(sample.Step))
	}

	type measuredAnchor struct {
		streams, kvTokens int
		nanos             float64
	}
	anchors := make([]measuredAnchor, 0, len(buckets))
	slopes := make([]float64, 0, len(buckets))
	for streams, byContext := range buckets {
		shortest, longest := math.MaxInt, 0
		for kvTokens := range byContext {
			shortest, longest = min(shortest, kvTokens), max(longest, kvTokens)
		}
		first := sortedMedian(byContext[shortest])
		anchors = append(anchors, measuredAnchor{streams, shortest, first})
		if longest > shortest {
			last := sortedMedian(byContext[longest])
			slopes = append(slopes, max(0, (last-first)/float64(longest-shortest)))
		}
	}
	if len(slopes) > 0 {
		cost.kvTokenNanos = sortedMedian(slopes)
	}
	slices.SortFunc(anchors, func(a, b measuredAnchor) int {
		return a.streams - b.streams
	})
	previous := 1.0
	for _, anchor := range anchors {
		intercept := max(previous, anchor.nanos-float64(anchor.kvTokens)*cost.kvTokenNanos)
		cost.anchors = append(cost.anchors, decodeAnchor{anchor.streams, intercept})
		previous = intercept
	}
	return cost
}

// Measured reports whether the fit incorporates at least one measured step.
func (c DecodeCost) Measured() bool {
	return len(c.anchors) > 0
}

func (c DecodeCost) trafficNanos(streams int) float64 {
	weights := c.weightNanos
	if c.weightAtWidth != nil {
		weights = c.weightAtWidth(streams)
	}
	return weights + float64(streams)*c.stateNanos
}

// StepTime estimates one iteration at the specified width and live context.
func (c DecodeCost) StepTime(streams, kvTokens int) time.Duration {
	if streams < 1 || kvTokens < 0 {
		return 0
	}
	var nanos float64
	if n := len(c.anchors); n == 0 {
		nanos = c.trafficNanos(streams)
	} else {
		right := sort.Search(n, func(i int) bool { return c.anchors[i].streams >= streams })
		switch {
		case right == 0:
			nanos = c.anchors[0].nanos
		case right < n:
			first, last := c.anchors[right-1], c.anchors[right]
			fraction := float64(streams-first.streams) / float64(last.streams-first.streams)
			nanos = first.nanos + fraction*(last.nanos-first.nanos)
		default:
			last := c.anchors[n-1]
			nanos = last.nanos
			if n >= 2 {
				first := c.anchors[n-2]
				slope := (last.nanos - first.nanos) / float64(last.streams-first.streams)
				nanos += slope * float64(streams-last.streams)
			} else if base := c.trafficNanos(last.streams); base > 0 {
				// A lone measured width includes its own state and expert
				// traffic. Scale only by the change in total traffic.
				nanos *= c.trafficNanos(streams) / base
			}
		}
	}
	nanos += float64(kvTokens) * c.kvTokenNanos
	if nanos >= float64(math.MaxInt64) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(max(1, math.Ceil(nanos)))
}
