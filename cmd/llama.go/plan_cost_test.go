package main

import (
	"testing"
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"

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
			if got := policy.permits(gpu.AdmissionState{Running: tc.active, CandidatePrompt: tc.candidate}); got != tc.want {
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
			if got := policy.permits(gpu.AdmissionState{Running: 15, KVTokens: 4800, CandidatePrompt: 220}); got != test.permit {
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
	if !policy.permits(gpu.AdmissionState{Running: 14, KVTokens: 4041, CandidatePrompt: 8192}) {
		t.Fatal("a wider decode batch above the rate floor was rejected for the long FIFO head")
	}
	if policy.permits(gpu.AdmissionState{Running: 14, KVTokens: 4041, CandidatePrompt: 24576}) {
		t.Fatal("admitted a prompt whose full context drops below the rate floor")
	}
}

func TestLatencyAdmissionRetainsSingleStreamRate(t *testing.T) {
	host := hwprobe.Host{GPUName: "Apple M2 Pro"}
	model := gpu.ModelMemory{TrainedContext: 16384, Weights: 1 << 30, Batchable: true}
	user := settings{userSet: map[string]bool{}}
	user.planning.profile = "latency"
	cal := &gpu.Calibration{Decode: []gpu.DecodeTiming{
		{Streams: 1, Step: 50 * time.Millisecond},
		{Streams: 2, Step: 55 * time.Millisecond},
	}}
	state := gpu.AdmissionState{Running: 1, KVTokens: 512, ShortestKV: 512, CandidatePrompt: 512}
	policy, err := makeAdmission(host, model, cal, user)
	if err != nil {
		t.Fatal(err)
	}
	if policy.permits(state) {
		t.Fatal("admitted a second stream at 90.9% of the single-stream rate")
	}
	user.userSet["min-stream-tps"] = true
	user.planning.minStreamTPS = 10
	policy, err = makeAdmission(host, model, cal, user)
	if err != nil {
		t.Fatal(err)
	}
	if !policy.permits(state) {
		t.Fatal("the explicit absolute floor did not override the relative floor")
	}
}

func TestLatencyAdmissionUsesFastestRequestInMixedContexts(t *testing.T) {
	cost := gpu.FitDecodeCost([]gpu.DecodeTiming{
		{Streams: 1, Step: 50 * time.Millisecond},
		{Streams: 2, Step: 50 * time.Millisecond},
		{Streams: 3, Step: 50 * time.Millisecond},
	}, 0, 1000)
	policy := AdmissionPolicy{retainedTPS: 0.98, MinThroughputGain: 0.01, cost: cost}
	policy.observed = collectDecodeObservations([]decodeObservation{
		{Streams: 3, KVTokens: 15000, Step: 55800 * time.Microsecond, Samples: matureDecodeSamples},
	})
	state := gpu.AdmissionState{Running: 2, KVTokens: 10000, ShortestKV: 5000, CandidatePrompt: 5000}
	if !policy.permits(state) {
		t.Fatal("rejected equal long requests within 2% of their single-stream rate")
	}
	state.ShortestKV = 100
	if policy.permits(state) {
		t.Fatal("admitted a mixed batch that would slow the shortest running request")
	}
	state.ShortestKV, state.CandidatePrompt = 5000, 100
	policy.observed = collectDecodeObservations([]decodeObservation{
		{Streams: 3, KVTokens: 10100, Step: 55800 * time.Microsecond, Samples: matureDecodeSamples},
	})
	if policy.permits(state) {
		t.Fatal("admitted a short queued request below its single-stream rate")
	}
}
