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
		{nil, []string{"--rope-freq-scale", "0.5"}, map[string]any{"qwen3.rope.scaling.type": "yarn"}, float32(2), "yarn", ""},
		{nil, []string{"--rope-freq-scale", "0.5"}, map[string]any{"qwen3.rope.scaling.type": "longrope"}, nil, "longrope", "pass --rope-scaling linear, yarn or none"},
		{map[string]string{"LLAMA_ARG_ROPE_SCALING_TYPE": "yarn"}, []string{"--rope-scale", "4"}, nil, float32(4), "yarn", ""},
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
		{"--rope-scaling", "ntk"},
	} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v was accepted", args)
		}
	}
}

func TestYaRNOverride(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		lookup := func(name string) (string, bool) { v, ok := env[name]; return v, ok }
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, lookup)
	}
	const p = "qwen3.rope.scaling."
	yarnModel := func() *gguf.RawFileHandle {
		return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{
			"general.architecture": "qwen3", p + "type": "yarn", p + "factor": float32(4),
			p + "original_context_length": uint32(32768),
		}}}
	}
	plainModel := func(arch string) *gguf.RawFileHandle {
		return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": arch}}}
	}
	for _, tc := range []struct {
		env  map[string]string
		args []string
		raw  func() *gguf.RawFileHandle
		want map[string]any
	}{
		{nil, nil, yarnModel, map[string]any{p + "type": "yarn", p + "original_context_length": uint32(32768), p + "yarn_beta_fast": nil}},
		{nil, []string{"--yarn-orig-ctx", "8192", "--yarn-beta-fast", "16", "--yarn-beta-slow", "2", "--yarn-ext-factor", "1"}, yarnModel,
			map[string]any{p + "original_context_length": uint32(8192), p + "yarn_beta_fast": float32(16), p + "yarn_beta_slow": float32(2), p + "yarn_ext_factor": float32(1)}},
		{map[string]string{"LLAMA_ARG_YARN_ORIG_CTX": "4096", "LLAMA_ARG_YARN_BETA_FAST": "24"}, nil, yarnModel,
			map[string]any{p + "original_context_length": uint32(4096), p + "yarn_beta_fast": float32(24)}},
		{nil, []string{"--yarn-beta-fast", "0.75"}, func() *gguf.RawFileHandle {
			raw := yarnModel()
			raw.Metadata[p+"yarn_beta_slow"] = float32(0.5)
			return raw
		}, map[string]any{p + "yarn_beta_fast": float32(0.75), p + "yarn_beta_slow": float32(0.5)}},
		// llama-server ignores --yarn-attn-factor under YaRN.
		{nil, []string{"--yarn-attn-factor", "2"}, yarnModel, map[string]any{p + "attn_factor": nil}},
		{nil, []string{"--rope-scaling", "yarn", "--rope-scale", "2", "--yarn-orig-ctx", "2048"}, func() *gguf.RawFileHandle { return plainModel("llama") },
			map[string]any{"llama.rope.scaling.type": "yarn", "llama.rope.scaling.factor": float32(2), "llama.rope.scaling.original_context_length": uint32(2048)}},
		// The --yarn-* corrections only apply under YaRN, as in llama-server.
		{nil, []string{"--yarn-orig-ctx", "2048", "--yarn-beta-fast", "8"}, func() *gguf.RawFileHandle { return plainModel("llama") },
			map[string]any{"llama.rope.scaling.original_context_length": nil, "llama.rope.scaling.yarn_beta_fast": nil}},
	} {
		cfg, err := parse(tc.env, tc.args...)
		if err != nil {
			t.Fatalf("%v %v: %v", tc.env, tc.args, err)
		}
		raw := tc.raw()
		if err := overrideRope(raw, cfg); err != nil {
			t.Fatalf("%v %v: %v", tc.env, tc.args, err)
		}
		for k, want := range tc.want {
			if got := raw.Metadata[k]; got != want {
				t.Errorf("%v %v: %s = %v (%T), want %v", tc.env, tc.args, k, got, got, want)
			}
		}
	}
	for _, tc := range []struct {
		args []string
		raw  func() *gguf.RawFileHandle
		want string
	}{
		{[]string{"--yarn-ext-factor", "0.5"}, yarnModel, "must be 1 with YaRN"},
		{[]string{"--yarn-ext-factor", "1"}, func() *gguf.RawFileHandle { return plainModel("llama") }, "needs YaRN scaling"},
		{[]string{"--yarn-attn-factor", "2"}, func() *gguf.RawFileHandle { return plainModel("llama") }, "needs YaRN scaling"},
		{[]string{"--yarn-beta-fast", "1", "--yarn-beta-slow", "2"}, yarnModel, "greater than --yarn-beta-slow"},
		{[]string{"--rope-scaling", "yarn", "--rope-scale", "2"}, func() *gguf.RawFileHandle { return plainModel("phi3") }, "not supported for phi3"},
		{[]string{"--rope-scaling", "yarn", "--rope-scale", "2"}, func() *gguf.RawFileHandle { return plainModel("gemma3") }, "not supported for gemma3"},
	} {
		cfg, err := parse(nil, tc.args...)
		if err != nil {
			t.Fatalf("%v: %v", tc.args, err)
		}
		if err := overrideRope(tc.raw(), cfg); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%v: error %v, want %q", tc.args, err, tc.want)
		}
	}
	for _, args := range [][]string{
		{"--yarn-orig-ctx", "-1"},
		{"--yarn-beta-fast", "NaN"},
		{"--yarn-ext-factor", "1e100"},
	} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v was accepted", args)
		}
	}
}
