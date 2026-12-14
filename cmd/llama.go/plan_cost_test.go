package main

import (
	"testing"
	"time"
)

func TestFitDecodeCostUsesLiveKVTokens(t *testing.T) {
	measurements := []DecodeTiming{
		{4, 8000, 60 * time.Millisecond},
		{1, 2000, 22 * time.Millisecond},
		{4, 2000, 54 * time.Millisecond},
		{1, 200, 19*time.Millisecond + 200*time.Microsecond},
		{1, 2000, 21 * time.Millisecond},
		{1, 2000, 20 * time.Millisecond},
		{0, 1, time.Nanosecond},
	}
	cost := fitDecodeCost(measurements, float64(40*time.Millisecond), 22)
	for _, tc := range []struct {
		streams, kvTokens int
		want              time.Duration
	}{
		{1, 2000, 21 * time.Millisecond},
		{4, 8000, 60 * time.Millisecond},
		{2, 2000, 32 * time.Millisecond},
		{5, 8000, 71 * time.Millisecond},
	} {
		if got := cost.stepTime(tc.streams, tc.kvTokens); got != tc.want {
			t.Errorf("%d streams with %d live KV tokens: got %s, want %s",
				tc.streams, tc.kvTokens, got, tc.want)
		}
	}
}

func TestAdmissionPolicyUsesFloorAndThroughputKnee(t *testing.T) {
	cost := fitDecodeCost([]DecodeTiming{
		{1, 0, 50 * time.Millisecond},
		{2, 0, 80 * time.Millisecond},
		{3, 0, 120 * time.Millisecond},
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

func TestDecodeCostFallback(t *testing.T) {
	cost := fitDecodeCost(nil, float64(30*time.Millisecond), 1000)
	if got := cost.stepTime(8, 32000); got != 62*time.Millisecond {
		t.Fatalf("bandwidth cost = %s, want 62ms", got)
	}
}
