package main

import (
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

func TestLlamaServerPresets(t *testing.T) {
	parse := func(args ...string) (settings, error) { return parseSettings(args, io.Discard, noEnvironment) }
	// The preset sets llama-server's options where it stands; later options win.
	cfg, err := parse("--fim-qwen-7b-default", "--port", "9000")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.modelSource.Repo != "ggml-org/Qwen2.5-Coder-7B-Q8_0-GGUF" || cfg.modelSource.File != "qwen2.5-coder-7b-q8_0.gguf" ||
		cfg.port != 9000 || cfg.batchSize != 1024 || cfg.microBatch != 1024 || cfg.totalContext != 0 {
		t.Errorf("fim preset then --port: %+v", cfg.modelSource)
	}
	if cfg, err = parse("--port", "9000", "-fim-qwen-1.5b-default"); err != nil || cfg.port != 8012 || cfg.batchSize != 1024 {
		t.Errorf("--port then fim preset: port %d, batch %d, %v", cfg.port, cfg.batchSize, err)
	}
	cfg, err = parse("--embd-gemma-default")
	if err != nil || !cfg.embedding || cfg.parallel != 32 || cfg.totalContext != 65536 || cfg.port != 8011 {
		t.Errorf("embedding preset: %+v, %v", cfg.modelSource, err)
	}
	cfg, err = parse("-m", "model.gguf", "--spec-default")
	if err != nil || cfg.speculative != gpu.SpeculativePromptLookup {
		t.Errorf("spec preset: speculative %q, %v", cfg.speculative, err)
	}
	for _, p := range llamaServerPresets {
		if _, err := parse("--" + p.name); err != nil && !strings.Contains(err.Error(), "--model") {
			t.Errorf("--%s: %v", p.name, err)
		}
	}
	gptOSS := expandPresets([]string{"--gpt-oss-20b-default"})
	for _, want := range [][]string{{"--hf-file", "gpt-oss-20b-mxfp4.gguf"}, {"--ctx-size", "262144"}, {"--temp", "1"}, {"--top-k", "0"}, {"--min-p", "0.01"}} {
		if i := slices.Index(gptOSS, want[0]); i < 0 || gptOSS[i+1] != want[1] {
			t.Errorf("gpt-oss preset %v lacks %v", gptOSS, want)
		}
	}
	if got := expandPresets([]string{"-m", "x", "--", "--spec-default"}); !slices.Equal(got, []string{"-m", "x", "--", "--spec-default"}) {
		t.Errorf("expanded after --: %v", got)
	}
	for _, name := range []string{"fim-qwen-7b-spec", "vision-gemma-4b-default"} {
		if _, err := parse("-m", "model.gguf", "--"+name); err == nil {
			t.Errorf("--%s was accepted", name)
		}
	}
}
