package main

import (
	"github.com/jxsl13/goai/nlp/gpu"
	"testing"
	"time"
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
