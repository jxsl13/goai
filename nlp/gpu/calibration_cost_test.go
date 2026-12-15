package gpu

import (
	"testing"
	"time"
)

func TestFitDecodeCostUsesLiveKVTokens(t *testing.T) {
	measurements := []DecodeTiming{
		{Streams: 4, KVTokens: 8000, Step: 60 * time.Millisecond},
		{Streams: 1, KVTokens: 2000, Step: 22 * time.Millisecond},
		{Streams: 4, KVTokens: 2000, Step: 54 * time.Millisecond},
		{Streams: 1, KVTokens: 200, Step: 19*time.Millisecond + 200*time.Microsecond},
		{Streams: 1, KVTokens: 2000, Step: 21 * time.Millisecond},
		{Streams: 1, KVTokens: 2000, Step: 20 * time.Millisecond},
		{Streams: 0, KVTokens: 1, Step: time.Nanosecond},
	}
	cost := FitDecodeCost(measurements, float64(40*time.Millisecond), 22)
	for _, tc := range []struct {
		streams, kvTokens int
		want              time.Duration
	}{
		{1, 2000, 21 * time.Millisecond},
		{4, 8000, 60 * time.Millisecond},
		{2, 2000, 32 * time.Millisecond},
		{5, 8000, 71 * time.Millisecond},
	} {
		if got := cost.StepTime(tc.streams, tc.kvTokens); got != tc.want {
			t.Errorf("%d streams with %d live KV tokens: got %s, want %s",
				tc.streams, tc.kvTokens, got, tc.want)
		}
	}
}

func TestDecodeCostFallback(t *testing.T) {
	cost := FitDecodeCost(nil, float64(30*time.Millisecond), 1000)
	if got := cost.StepTime(8, 32000); got != 62*time.Millisecond {
		t.Fatalf("bandwidth cost = %s, want 62ms", got)
	}
}

func TestRoutedDecodeCostTracksExpertTraffic(t *testing.T) {
	model := ModelMemory{
		Weights: 6400, MetalWeights: 6000,
		routedWeights: []routedDecodeWeights{{bytes: 4800, largestExpert: 300, experts: 16, topK: 2}},
	}
	for width, want := range map[int]int64{1: 1800, 2: 2400, 4: 3600, 8: 6000, 16: 6000} {
		if got := model.decodeWeightBytes(width); got != want {
			t.Errorf("%d streams read %d bytes, want %d", width, got, want)
		}
	}
	const bandwidth = 1e9 // one nanosecond per byte
	cold := model.DecodeCost(nil, bandwidth, false)
	if got := cold.StepTime(4, 0); got != 3600*time.Nanosecond {
		t.Errorf("cold four-stream step = %v", got)
	}
	first := DecodeTiming{Streams: 1, Step: 5 * time.Microsecond}
	anchor := model.DecodeCost([]DecodeTiming{first}, bandwidth, false)
	if got := anchor.StepTime(4, 0); got != 10*time.Microsecond {
		t.Errorf("four-stream step with one measured anchor = %v", got)
	}
	second := DecodeTiming{Streams: 4, Step: 8 * time.Microsecond}
	fit := model.DecodeCost([]DecodeTiming{first, second}, bandwidth, false)
	if got := fit.StepTime(4, 0); got != second.Step {
		t.Errorf("measured four-stream step = %v, want %v", got, second.Step)
	}
}
