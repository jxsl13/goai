package main

import (
	"math"
	"slices"
	"sort"
	"time"
)

// DecodeTiming is one observed decode step at a given active width and total
// number of resident KV tokens across those sequences.
type DecodeTiming struct {
	Streams  int
	KVTokens int
	Step     time.Duration
}

// Calibration contains the model-specific measurements used to build a plan.
type Calibration struct {
	Decode []DecodeTiming
}

type decodeAnchor struct {
	streams int
	nanos   float64
}

// decodeCost represents T(n) + gamma*S. The anchors contain T(n), independent
// of the context length at which each anchor was measured.
type decodeCost struct {
	anchors      []decodeAnchor
	weightNanos  float64
	kvTokenNanos float64
}

func sortedMedian(samples []float64) float64 {
	slices.Sort(samples)
	mid := len(samples) / 2
	if len(samples)%2 == 0 {
		return (samples[mid-1] + samples[mid]) / 2
	}
	return samples[mid]
}

func fitDecodeCost(measured []DecodeTiming, weightNanos, kvTokenNanos float64) decodeCost {
	cost := decodeCost{weightNanos: weightNanos, kvTokenNanos: kvTokenNanos}
	buckets := make(map[int]map[int][]float64)
	for _, sample := range measured {
		if sample.Streams < 1 || sample.KVTokens < 0 || sample.Step <= 0 {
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

func (c decodeCost) stepTime(streams, kvTokens int) time.Duration {
	if streams < 1 || kvTokens < 0 {
		return 0
	}
	nanos := c.weightNanos
	if n := len(c.anchors); n != 0 {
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
			}
		}
	}
	nanos += float64(kvTokens) * c.kvTokenNanos
	if nanos >= float64(math.MaxInt64) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(max(1, math.Ceil(nanos)))
}

// AdmissionPolicy describes decode admission for an already memory-eligible
// request. StallBudget bounds prompt work added to an iteration.
type AdmissionPolicy struct {
	MinStreamTPS      float64
	MinThroughputGain float64
	StallBudget       time.Duration
	cost              decodeCost
}

// permits applies the speed rules after the scheduler checks KV capacity.
// The first request always has access to the single-stream path.
func (p AdmissionPolicy) permits(active, liveKV, candidatePrompt int) bool {
	if active < 0 || liveKV < 0 || candidatePrompt < 0 || active == math.MaxInt || liveKV > math.MaxInt-candidatePrompt {
		return false
	}
	if active == 0 {
		return true
	}
	next := p.cost.stepTime(active+1, liveKV+candidatePrompt)
	if float64(time.Second)/float64(next) < p.MinStreamTPS {
		return false
	}
	now := p.cost.stepTime(active, liveKV)
	return float64(active+1)/float64(next) >= (1+p.MinThroughputGain)*float64(active)/float64(now)
}
