package main

import (
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

func TestPlannedSchedulerUsesAdmissionAndMixedRowBudget(t *testing.T) {
	plan := Plan{
		TokenBudget: 32, PrefillChunk: 16, PromptChunk: 3, LookupLimit: 4, Speculation: gpu.SpeculativeOff,
		Admission: AdmissionPolicy{
			Adaptive: true, MinStreamTPS: 10, MinThroughputGain: 0.01,
			cost: gpu.FitDecodeCost([]gpu.DecodeTiming{
				{Streams: 1, KVTokens: 0, Step: 50 * time.Millisecond},
				{Streams: 2, KVTokens: 0, Step: 80 * time.Millisecond},
			}, 0, 1000),
		},
	}
	cfg := plannedSchedulerConfig(settings{cachePrompt: true}, plan)
	if cfg.TokenBudget != 32 || cfg.PrefillBatch != 16 || cfg.PrefillChunk != 3 || cfg.LookupLimit != 4 || !cfg.ReusePrompt || cfg.Speculative != gpu.SpeculativeOff {
		t.Fatalf("planned scheduler settings not applied: %+v", cfg)
	}
	if cfg.Admit == nil ||
		!cfg.Admit(gpu.AdmissionState{Running: 1, CandidatePrompt: 1000}) ||
		cfg.Admit(gpu.AdmissionState{Running: 1, CandidatePrompt: 30000}) {
		t.Fatal("scheduler callback did not use the planned live-context cost")
	}
	plan.Admission.Adaptive = false
	if cfg := plannedSchedulerConfig(settings{}, plan); cfg.Admit != nil {
		t.Fatal("an explicit hard cap must run without an adaptive admission callback")
	}
}
