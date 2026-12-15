package main

import (
	"io"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
)

func TestRopeFreqBaseOverride(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, lookup)
	}
	for _, tc := range []struct {
		env  map[string]string
		args []string
		want any
	}{
		{nil, nil, float32(5e6)},
		{nil, []string{"--rope-freq-base", "0"}, float32(5e6)},
		{nil, []string{"--rope-freq-base", "100000"}, float32(100000)},
		{map[string]string{"LLAMA_ARG_ROPE_FREQ_BASE": "20000"}, nil, float32(20000)},
	} {
		cfg, err := parse(tc.env, tc.args...)
		if err != nil {
			t.Fatalf("%v %v: %v", tc.env, tc.args, err)
		}
		raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "qwen3", "qwen3.rope.freq_base": float32(5e6)}}}
		if err := overrideRope(raw, cfg); err != nil {
			t.Fatal(err)
		}
		if got := raw.Metadata["qwen3.rope.freq_base"]; got != tc.want {
			t.Errorf("%v %v: rope.freq_base %v (%T), want %v", tc.env, tc.args, got, got, tc.want)
		}
	}
	for _, v := range []string{"-1", "1", "0.5", "NaN", "Inf", "1e100", "1.00000001", "1e-100"} {
		if _, err := parse(nil, "--rope-freq-base", v); err == nil {
			t.Errorf("--rope-freq-base %s was accepted", v)
		}
	}
}

func TestRopeScaleOverride(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, lookup)
	}
	model := func(arch string, meta map[string]any) *gguf.RawFileHandle {
		m := map[string]any{"general.architecture": arch}
		for k, v := range meta {
			m[k] = v
		}
		return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: m}}
	}
	for _, tc := range []struct {
		env              map[string]string
		args             []string
		meta             map[string]any
		factor, kind     any
		wantErrSubstring string
	}{
		{nil, []string{"--rope-freq-scale", "0.5"}, nil, float32(2), nil, ""},
		{nil, []string{"--rope-scale", "4"}, nil, float32(4), nil, ""},
		{map[string]string{"LLAMA_ARG_ROPE_SCALE": "2"}, nil, nil, float32(2), nil, ""},
		{map[string]string{"LLAMA_ARG_ROPE_FREQ_SCALE": "0.25"}, nil, nil, float32(4), nil, ""},
		{nil, []string{"--rope-scaling", "none"}, map[string]any{"qwen3.rope.scaling.factor": float32(4)}, float32(4), "none", ""},
		{map[string]string{"LLAMA_ARG_ROPE_SCALING_TYPE": "linear"}, nil, map[string]any{"qwen3.rope.scaling.type": "yarn", "qwen3.rope.scaling.factor": float32(4)}, float32(4), "linear", ""},
		{nil, []string{"--rope-freq-scale", "0.5"}, map[string]any{"qwen3.rope.scaling.type": "yarn"}, nil, "yarn", "pass --rope-scaling linear or none"},
	} {
		cfg, err := parse(tc.env, tc.args...)
		if err != nil {
			t.Fatalf("%v %v: %v", tc.env, tc.args, err)
		}
		raw := model("qwen3", tc.meta)
		err = overrideRope(raw, cfg)
		if tc.wantErrSubstring != "" {
			if err == nil || !strings.Contains(err.Error(), tc.wantErrSubstring) {
				t.Errorf("%v %v: error %v, want %q", tc.env, tc.args, err, tc.wantErrSubstring)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%v %v: %v", tc.env, tc.args, err)
		}
		if got := raw.Metadata["qwen3.rope.scaling.factor"]; got != tc.factor {
			t.Errorf("%v %v: factor %v, want %v", tc.env, tc.args, got, tc.factor)
		}
		if got := raw.Metadata["qwen3.rope.scaling.type"]; got != tc.kind {
			t.Errorf("%v %v: type %v, want %v", tc.env, tc.args, got, tc.kind)
		}
	}
	cfg, err := parse(nil, "--rope-scale", "2")
	if err != nil {
		t.Fatal(err)
	}
	if err := overrideRope(model("gemma3", nil), cfg); err == nil {
		t.Error("linear scaling was accepted for gemma3")
	}
	for _, args := range [][]string{
		{"--rope-scale", "2", "--rope-freq-scale", "0.5"},
		{"--rope-freq-scale", "-1"},
		{"--rope-scale", "NaN"},
		{"--rope-scale", "1e100"},
		{"--rope-freq-scale", "1e-100"},
		{"--rope-freq-scale", "1e100"},
		{"--rope-scaling", "yarn"},
		{"--rope-scaling", "ntk"},
	} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v was accepted", args)
		}
	}
}
