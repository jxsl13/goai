package main

import (
	"errors"
	"io"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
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

func TestWarmupToken(t *testing.T) {
	meta := map[string]any{"tokenizer.ggml.tokens": make([]any, 4), "tokenizer.ggml.bos_token_id": uint32(1), "tokenizer.ggml.eos_token_id": uint32(2), "tokenizer.ggml.cls_token_id": uint32(3)}
	for i, key := range []string{"bos", "eos", "cls"} {
		if got := warmupToken(meta); got != i+1 {
			t.Fatalf("expected %s, got %d", key, got)
		}
		meta["tokenizer.ggml."+key+"_token_id"] = uint32(4)
	}
	if warmupToken(meta) != 0 {
		t.Fatal("expected token zero without valid markers")
	}
}

type warmupProbe struct {
	gpudecode.BatchedLlama
	released bool
	failure  error
	token    int32
}

func (p *warmupProbe) NewSequence() gpudecode.BatchSequence { return p }
func (p *warmupProbe) Len() int                             { return 0 }
func (p *warmupProbe) Release()                             { p.released = true }
func (p *warmupProbe) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	if len(active) != 1 || active[0] != p || len(tokens) != 1 || p.released {
		return nil, errors.New("invalid warmup step")
	}
	p.token = tokens[0]
	return nil, p.failure
}

func TestWarmMetalDecoderReleasesSequence(t *testing.T) {
	for _, failure := range []error{nil, errors.New("decode failed")} {
		probe := &warmupProbe{failure: failure}
		err := warmMetalDecoder(probe, 7)
		if !errors.Is(err, failure) || !probe.released || probe.token != 7 {
			t.Fatalf("warmup got token %d, released %t, error %v", probe.token, probe.released, err)
		}
	}
}

func TestCheckpointSpacingSettings(t *testing.T) {
	for _, tc := range []struct {
		args []string
		env  string
		want int
	}{
		{nil, "", 0},
		{nil, "160", 160},
		{[]string{"-cms", "65"}, "bad", 65},
		{[]string{"--checkpoint-min-step=0"}, "128", 1},
		{[]string{"-cms", "-1"}, "", -1},
		{nil, "-1", -1},
		{[]string{"--checkpoint-min-step=2147483648"}, "", -1},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, func(name string) (string, bool) {
			return tc.env, name == "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT" && tc.env != ""
		})
		if tc.want < 0 {
			if err == nil {
				t.Errorf("accepted args %v, env %q", tc.args, tc.env)
			}
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		got := plannedSchedulerConfig(cfg, Plan{}).CheckpointInterval
		if got != tc.want || len(cfg.compatNotes) != 0 || cfg.userSet["checkpoint-min-step"] != (tc.env != "" || len(tc.args) > 0) {
			t.Errorf("args %v env %q: interval %d, notes %v, flags %v", tc.args, tc.env, got, cfg.compatNotes, cfg.userSet)
		}
	}
}

func TestContextCheckpointLimit(t *testing.T) {
	for _, tc := range []struct {
		args []string
		env  string
		want int
	}{
		{nil, "", 32},
		{nil, "2", 2},
		{[]string{"-ctxcp", "1"}, "bad", 1},
		{[]string{"--ctx-checkpoints=0"}, "2", -1},
		{[]string{"--swa-checkpoints", "4"}, "", 4},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture.gguf"}, tc.args...), io.Discard, func(name string) (string, bool) {
			return tc.env, name == "LLAMA_ARG_CTX_CHECKPOINTS" && tc.env != ""
		})
		if err != nil {
			t.Fatal(err)
		}
		got := plannedSchedulerConfig(cfg, Plan{}).MaxCheckpoints
		if got != tc.want || len(cfg.compatNotes) != 0 || cfg.userSet["ctx-checkpoints"] != (tc.env != "" || len(tc.args) > 0) {
			t.Errorf("args %v env %q: limit %d, notes %v, flags %v", tc.args, tc.env, got, cfg.compatNotes, cfg.userSet)
		}
	}
	for _, value := range []string{"-1", "2147483648"} {
		if _, err := parseSettings([]string{"-m", "fixture.gguf", "--ctx-checkpoints", value}, io.Discard, noEnvironment); err == nil {
			t.Errorf("accepted checkpoint limit %s", value)
		}
	}
}

func TestContinuousBatchingOptions(t *testing.T) {
	for _, tc := range []struct {
		args     []string
		env      string
		disabled bool
	}{
		{nil, "", false},
		{nil, "0", true},
		{nil, "disabled", true},
		{nil, "off", true},
		{nil, "enabled", false},
		{nil, "on", false},
		{[]string{"-cb"}, "false", false},
		{[]string{"-nocb"}, "true", true},
		{[]string{"--cont-batching", "--no-cont-batching"}, "", true},
		{[]string{"--no-cont-batching", "--cont-batching"}, "", false},
		{[]string{"--no-cont-batching=false"}, "0", false},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, func(k string) (string, bool) {
			return tc.env, k == "LLAMA_ARG_CONT_BATCHING" && tc.env != ""
		})
		if err != nil {
			t.Fatal(err)
		}
		got := plannedSchedulerConfig(cfg, Plan{})
		if got.DisableContinuousBatching != tc.disabled || len(cfg.compatNotes) > 0 || cfg.userSet["cont-batching"] != (len(tc.args) > 0 || tc.env != "") {
			t.Errorf("args %v env %q: disabled=%t notes=%v flags=%v", tc.args, tc.env, got.DisableContinuousBatching, cfg.compatNotes, cfg.userSet)
		}
	}
}

func TestAdaptivePlanPacesPromptSteps(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name   string
		policy AdmissionPolicy
		want   time.Duration
	}{
		{"balanced", AdmissionPolicy{Adaptive: true, MinStreamTPS: 10}, 100 * time.Millisecond},
		{"tiny floor", AdmissionPolicy{Adaptive: true, MinStreamTPS: 1e-300}, time.Hour},
		{"latency", AdmissionPolicy{Adaptive: true, MinStreamTPS: 30, retainedTPS: 0.98}, 0},
		{"fixed slots", AdmissionPolicy{MinStreamTPS: 10}, 0},
	} {
		if got := plannedSchedulerConfig(cfg, Plan{Admission: tc.policy}).TargetStep; got != tc.want {
			t.Errorf("%s: target step %s, want %s", tc.name, got, tc.want)
		}
	}
}

func TestPrefillProfiles(t *testing.T) {
	for _, profile := range []string{"", "latency", "balanced", "throughput", "first-response"} {
		args := []string{"-m", "fixture"}
		if profile != "" {
			args = append(args, "--profile", profile)
		}
		cfg, err := parseSettings(args, io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		plan := plannedSchedulerConfig(cfg, Plan{})
		if got := plan.PreferFirstResponse; got != (profile == "first-response") {
			t.Errorf("profile %q set PreferFirstResponse to %t", profile, got)
		}
		if got := plan.PreferPrefillThroughput; got != (profile == "throughput") {
			t.Errorf("profile %q set PreferPrefillThroughput to %t", profile, got)
		}
	}
}
