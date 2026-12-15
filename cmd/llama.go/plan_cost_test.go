package main

import (
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

func TestAdmissionPolicyUsesFloorAndThroughputKnee(t *testing.T) {
	cost := gpu.FitDecodeCost([]gpu.DecodeTiming{
		{Streams: 1, KVTokens: 0, Step: 50 * time.Millisecond},
		{Streams: 2, KVTokens: 0, Step: 80 * time.Millisecond},
		{Streams: 3, KVTokens: 0, Step: 120 * time.Millisecond},
	}, float64(60*time.Millisecond), 1000)
	policy := AdmissionPolicy{
		MinStreamTPS: 10, MinThroughputGain: 0.01,
		StallBudget: 200 * time.Millisecond, cost: cost,
	}
	for _, tc := range []struct {
		name      string
		active    int
		candidate int
		want      bool
	}{
		{"lone request", 0, 100000, true},
		{"short prompt increases throughput", 1, 1000, true},
		{"long prompt crosses floor", 1, 30000, false},
		{"extra stream at the knee waits", 2, 0, false},
		{"invalid negative prompt", 1, -1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := policy.permits(tc.active, 0, tc.candidate); got != tc.want {
				t.Fatalf("admission = %t, want %t", got, tc.want)
			}
		})
	}
}

func TestAdmissionComparesAdjacentWidthsAtSameTimingBaseline(t *testing.T) {
	cost := gpu.FitDecodeCost([]gpu.DecodeTiming{
		{Streams: 8, KVTokens: 4096, Step: 57678 * time.Microsecond},
		{Streams: 16, KVTokens: 8192, Step: 96573 * time.Microsecond},
	}, 0, 394)
	policy := AdmissionPolicy{MinStreamTPS: 10, MinThroughputGain: 0.01, cost: cost}
	next := decodeObservation{Streams: 16, KVTokens: 5020, Step: 96400 * time.Microsecond, Samples: matureDecodeSamples}
	current := decodeObservation{Streams: 15, KVTokens: 4800, Step: 90 * time.Millisecond, Samples: matureDecodeSamples}
	for _, test := range []struct {
		name    string
		samples []decodeObservation
		permit  bool
	}{
		{name: "one measured width anchors the transition", samples: []decodeObservation{next}, permit: true},
		{name: "two measured widths expose the throughput loss", samples: []decodeObservation{current, next}},
		{name: "measured current width predicts that the next width misses the floor", samples: []decodeObservation{
			{Streams: 15, KVTokens: 4800, Step: 97 * time.Millisecond, Samples: matureDecodeSamples},
		}},
		{name: "measured candidate below the stream-rate floor", samples: []decodeObservation{
			{Streams: 16, KVTokens: 5020, Step: 101 * time.Millisecond, Samples: matureDecodeSamples},
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			policy.observed = collectDecodeObservations(test.samples)
			if got := policy.permits(15, 4800, 220); got != test.permit {
				t.Fatalf("admission = %t, want %t", got, test.permit)
			}
		})
	}
}

func TestAdmissionKeepsTheRateFloorForLongQueuedPrompts(t *testing.T) {
	cost := gpu.FitDecodeCost([]gpu.DecodeTiming{
		{Streams: 14, KVTokens: 4041, Step: 86 * time.Millisecond},
		{Streams: 15, KVTokens: 4041, Step: 91 * time.Millisecond},
	}, 0, 400)
	policy := AdmissionPolicy{MinStreamTPS: 10, MinThroughputGain: 0.01, cost: cost}
	if !policy.permits(14, 4041, 8192) {
		t.Fatal("a wider decode batch above the rate floor was rejected for the long FIFO head")
	}
	if policy.permits(14, 4041, 24576) {
		t.Fatal("admitted a prompt whose full context drops below the rate floor")
	}
}
