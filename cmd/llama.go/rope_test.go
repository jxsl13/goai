package main

import (
	"io"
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
		overrideRope(raw, cfg)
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
