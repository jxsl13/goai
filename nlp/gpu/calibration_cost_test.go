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
