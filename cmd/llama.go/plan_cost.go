package main

import (
	"math"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

// AdmissionPolicy describes decode admission for an already memory-eligible
// request. StallBudget bounds prompt work added to an iteration.
type AdmissionPolicy struct {
	// Adaptive enables the speed check for an otherwise eligible sequence.
	Adaptive bool
	// MinStreamTPS is the floor in tokens per second for each admitted stream.
	MinStreamTPS float64
	// MinThroughputGain is the minimum fractional aggregate gain for another stream.
	MinThroughputGain float64
	// StallBudget limits the duration of a mixed prompt and decode iteration.
	StallBudget time.Duration
	cost        gpu.DecodeCost
	observed    decodeObservations
}

// permits applies the speed rules after the scheduler checks KV capacity.
// The first request always has access to the single-stream path.
func (p AdmissionPolicy) permits(active, liveKV, candidatePrompt int) bool {
	return p.permitsWith(active, liveKV, candidatePrompt, p.observed)
}

func (p AdmissionPolicy) stepTime(streams, liveKV int) time.Duration {
	return p.observed.stepTime(p.cost, streams, liveKV)
}

func (p AdmissionPolicy) permitsWith(active, liveKV, candidatePrompt int, observed decodeObservations) bool {
	if active < 0 || liveKV < 0 || candidatePrompt < 0 || active == math.MaxInt || liveKV > math.MaxInt-candidatePrompt {
		return false
	}
	if active == 0 {
		return true
	}
	now, next := observed.transition(p.cost, active, liveKV, candidatePrompt)
	if float64(time.Second)/float64(next) < p.MinStreamTPS {
		return false
	}
	// Compare widths at the proposed KV footprint so the extra reads from
	// a long queued prompt do not mask the throughput gain from batching it.
	contextCost := p.cost.StepTime(active, liveKV+candidatePrompt) - p.cost.StepTime(active, liveKV)
	now += min(time.Duration(math.MaxInt64)-now, contextCost)
	return float64(active+1)/float64(next) >= (1+p.MinThroughputGain)*float64(active)/float64(now)
}
