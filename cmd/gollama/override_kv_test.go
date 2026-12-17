package main

import (
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
)

func TestCSVRowMatchesLlamaServer(t *testing.T) {
	for in, want := range map[string][]string{
		"a,b":             {"a", "b"},
		`"a,b",c`:         {"a,b", "c"},
		`x"y,z`:           {`x"y`, "z"},
		`"say ""hi""",`:   {`say "hi"`, ""},
		"":                {""},
		`"unterminated,x`: {"unterminated,x"},
	} {
		if got := csvRow(in); !slices.Equal(got, want) {
			t.Errorf("csvRow(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestOverrideKV(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf",
		"--override-kv", "tokenizer.ggml.add_bos_token=bool:false,qwen3.rope.freq_base=float:100000",
		"--override-kv", `qwen3.context_length=int:1024,"general.name=str:a,b",new.label=str:say "hi",new.count=int:7,new.neg=int:-1,new.ratio=float:0.5`,
	}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	meta := map[string]any{
		"tokenizer.ggml.add_bos_token": true,
		"qwen3.rope.freq_base":         float32(5e6),
		"qwen3.context_length":         uint32(262144),
		"general.name":                 "Qwen3",
	}
	if err := applyKVOverrides(meta, cfg.kvOverrides); err != nil {
		t.Fatal(err)
	}
	for key, want := range map[string]any{
		"tokenizer.ggml.add_bos_token": false,
		"qwen3.rope.freq_base":         float32(100000),
		"qwen3.context_length":         uint32(1024),
		"general.name":                 "a,b",
		"new.label":                    `say "hi"`,
		"new.count":                    uint32(7),
		"new.neg":                      int64(-1),
		"new.ratio":                    float32(0.5),
	} {
		if got := meta[key]; got != want {
			t.Errorf("%s = %v (%T), want %v (%T)", key, got, got, want, want)
		}
	}
	for _, value := range []string{
		"novalue", "k=str", "k=float:NaN", "k=float:Inf", "k=int", "k=int:1x", "k=bool:yes", "k=double:1", "=int:1",
		strings.Repeat("k", 128) + "=int:1", "k=str:" + strings.Repeat("v", 128),
	} {
		if _, err := parseSettings([]string{"-m", "fixture.gguf", "--override-kv", value}, io.Discard, noEnvironment); err == nil {
			t.Errorf("--override-kv %.40s was accepted", value)
		}
	}
	for _, tc := range []struct {
		old  any
		spec string
	}{
		{uint32(4), "k=int:-1"},
		{int8(4), "k=int:200"},
		{"text", "k=int:1"},
		{uint32(4), "k=str:x"},
		{true, "k=float:1"},
		{float32(1), "k=float:1e300"},
	} {
		overrides, err := parseKVOverrides(tc.spec)
		if err != nil {
			t.Fatal(err)
		}
		if err := applyKVOverrides(map[string]any{"k": tc.old}, overrides); err == nil {
			t.Errorf("%s over %T(%v) was accepted", tc.spec, tc.old, tc.old)
		}
	}
}

func TestRopeOptionsWinOverKVOverrides(t *testing.T) {
	cfg, err := parseSettings([]string{"-m", "fixture.gguf", "--override-kv", "qwen3.rope.freq_base=float:1000,qwen3.context_length=int:1024",
		"--rope-freq-base", "20000"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{
		"general.architecture": "qwen3", "qwen3.rope.freq_base": float32(5e6), "qwen3.context_length": uint32(262144)}}}
	if err := overrideMetadata(raw, cfg); err != nil {
		t.Fatal(err)
	}
	if got := raw.Metadata["qwen3.rope.freq_base"]; got != float32(20000) {
		t.Errorf("rope.freq_base %v, want the --rope-freq-base value 20000", got)
	}
	if got := raw.Metadata["qwen3.context_length"]; got != uint32(1024) {
		t.Errorf("context_length %v, want the override 1024", got)
	}
}
