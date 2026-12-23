package main

import (
	"flag"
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
	cfg, err = parse("-m", "model.gguf", "--spec-default")
	if err != nil || cfg.speculative != gpu.SpeculativePromptLookup {
		t.Errorf("spec preset: speculative %q, %v", cfg.speculative, err)
	}
	for _, p := range llamaServerPresets {
		if _, err := parse("--" + p.name); err != nil && !strings.Contains(err.Error(), "--model") {
			t.Errorf("--%s: %v", p.name, err)
		}
	}
	cfg, err = parse("--gpt-oss-20b-default")
	if err != nil || cfg.modelSource.File != "gpt-oss-20b-mxfp4.gguf" || cfg.totalContext != 262144 || cfg.parallel != 2 || cfg.batchSize != 32768 || !cfg.userSet["temp"] || !cfg.userSet["top-k"] || !cfg.userSet["min-p"] {
		t.Fatalf("GPT-OSS preset: file %q, context %d, options %v, error %v", cfg.modelSource.File, cfg.totalContext, cfg.userSet, err)
	}
	fs := flag.NewFlagSet("preset", flag.ContinueOnError)
	registerPresets(fs)
	if err := fs.Parse([]string{"--", "--spec-default"}); err != nil || !slices.Equal(fs.Args(), []string{"--spec-default"}) {
		t.Fatalf("parsed after --: %v %v", fs.Args(), err)
	}
	cfg, err = parse("-m", "model.gguf", "--alias", "--spec-default", "--fim-qwen-7b-default=false")
	if err != nil || !slices.Equal(cfg.aliases, []string{"--spec-default"}) || cfg.modelSource.Repo != "" {
		t.Fatalf("expanded a flag value or disabled preset: %v, %v", cfg.aliases, err)
	}
	cfg, err = parse("--fim-qwen-7b-default=true", "--offline")
	if err != nil || !cfg.modelSource.Offline || cfg.port != 8012 || !cfg.userSet["batch-size"] {
		t.Fatalf("explicit preset or offline flag lost: %v", err)
	}
	cfg, err = parse("--fim-qwen-14b-spec", "--spec-type", "draft-simple")
	if err != nil || cfg.modelSource.Repo != "ggml-org/Qwen2.5-Coder-14B-Q8_0-GGUF" || cfg.modelSource.File != "qwen2.5-coder-14b-q8_0.gguf" ||
		cfg.draft.repo != "ggml-org/Qwen2.5-Coder-0.5B-Q8_0-GGUF" || cfg.speculative != gpu.SpeculativeDraft || cfg.port != 8012 {
		t.Fatalf("14b spec preset: %+v %+v %q, %v", cfg.modelSource, cfg.draft, cfg.speculative, err)
	}
	// Like llama-server, the preset's draft does not draft on its own.
	cfg, err = parse("--fim-qwen-7b-spec")
	if err != nil || cfg.modelSource.File != "qwen2.5-coder-7b-q8_0.gguf" || cfg.draft.repo != "" || !strings.Contains(strings.Join(cfg.compatNotes, ";"), "has no effect") {
		t.Fatalf("7b spec preset: %+v %+v %q, %v", cfg.modelSource, cfg.draft, cfg.compatNotes, err)
	}
	cfg, err = parse("--embd-gemma-default")
	if err != nil || cfg.modelSource.File != "embeddinggemma-300M-qat-Q4_0.gguf" || !cfg.embedding || cfg.port != 8011 || cfg.parallel != 32 || cfg.totalContext != 65536 {
		t.Fatalf("EmbeddingGemma preset: %+v embedding %v port %d, %v", cfg.modelSource, cfg.embedding, cfg.port, err)
	}
	for _, size := range []string{"4b", "12b"} {
		cfg, err = parse("--vision-gemma-" + size + "-default")
		if err != nil || cfg.modelSource.Repo != "ggml-org/gemma-3-"+size+"-it-qat-GGUF" || cfg.port != 8014 || cfg.totalContext != 0 || !cfg.mmprojAuto {
			t.Fatalf("vision Gemma %s preset: %+v port %d ctx %d auto %v, %v", size, cfg.modelSource, cfg.port, cfg.totalContext, cfg.mmprojAuto, err)
		}
	}
}
