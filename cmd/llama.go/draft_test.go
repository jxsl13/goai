package main

import (
	"io"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

func TestDraftModelSettings(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, func(k string) (string, bool) {
			v, ok := env[k]
			return v, ok
		})
	}
	cfg, err := parse(nil, "-md", "draft.gguf", "--spec-type", "draft-simple", "--spec-draft-n-max", "5", "--spec-draft-n-min", "2", "--draft-p-min", "0.6")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.speculative != gpu.SpeculativeDraft || cfg.draft != (draftSettings{"draft.gguf", 5, 2, 0.6}) {
		t.Fatalf("parsed %q %+v", cfg.speculative, cfg.draft)
	}
	cfg, err = parse(map[string]string{"LLAMA_ARG_SPEC_DRAFT_MODEL": "d.gguf", "LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}, "--speculative", "draft")
	if err != nil || cfg.draft != (draftSettings{"d.gguf", 4, 0, 0}) {
		t.Fatalf("env: %+v, %v", cfg.draft, err)
	}
	// Like llama-server, a draft model alone does not draft.
	cfg, err = parse(nil, "--model-draft", "d.gguf")
	if err != nil || cfg.draft.path != "" || cfg.speculative == gpu.SpeculativeDraft || !strings.Contains(strings.Join(cfg.compatNotes, ";"), "--spec-draft-model has no effect") {
		t.Fatalf("draft without draft-simple: %q %+v %q %v", cfg.speculative, cfg.draft, cfg.compatNotes, err)
	}
	for _, args := range [][]string{
		{"--spec-type", "draft-simple"},
		{"-md", "d.gguf", "--spec-type", "draft-simple", "--spec-draft-n-max", "0"},
		{"-md", "d.gguf", "--spec-type", "draft-simple", "--spec-draft-n-max", "25"},
		{"-md", "d.gguf", "--spec-type", "draft-simple", "--spec-draft-p-min", "1.5"},
		{"-md", "d.gguf", "--spec-type", "draft-simple", "--spec-draft-sampling", "probabilistic"},
		{"-md", "d.gguf", "--spec-type", "draft-simple", "-ngl", "0"},
	} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v accepted", args)
		}
	}
	if _, err := parse(nil, "-md", "d.gguf", "--spec-type", "draft-simple", "--spec-draft-sampling", "greedy"); err != nil {
		t.Errorf("greedy draft sampling: %v", err)
	}
}

func TestDraftVocabularyMatches(t *testing.T) {
	tokens := func(n int, last string) []any {
		v := make([]any, n)
		for i := range v {
			v[i] = "t"
		}
		v[n-1] = last
		return v
	}
	target := map[string]any{"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.bos_token_id": uint32(1), "tokenizer.ggml.tokens": tokens(10, "x")}
	same := func(edit func(map[string]any)) map[string]any {
		d := map[string]any{}
		for k, v := range target {
			d[k] = v
		}
		edit(d)
		return d
	}
	for name, draft := range map[string]map[string]any{
		"identical":                     same(func(map[string]any) {}),
		"unused BOS id differs":         same(func(d map[string]any) { delete(d, "tokenizer.ggml.bos_token_id") }),
		"explicit false add_bos":        same(func(d map[string]any) { d["tokenizer.ggml.add_bos_token"] = false }),
		"padded vocabulary":             same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = append(tokens(10, "x"), "pad") }),
		"control tokens below 5 differ": same(func(d map[string]any) { v := tokens(10, "x"); v[2] = "other"; d["tokenizer.ggml.tokens"] = v }),
	} {
		if err := draftVocabularyMatches(target, draft); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, draft := range map[string]map[string]any{
		"tokenizer":  same(func(d map[string]any) { d["tokenizer.ggml.model"] = "llama" }),
		"add_bos":    same(func(d map[string]any) { d["tokenizer.ggml.add_bos_token"] = true }),
		"token text": same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(10, "y") }),
		"smaller":    same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(9, "x") }),
		"far larger": same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(200, "x") }),
	} {
		if err := draftVocabularyMatches(target, draft); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	bos := same(func(d map[string]any) { d["tokenizer.ggml.add_bos_token"] = true })
	if err := draftVocabularyMatches(bos, same(func(d map[string]any) {
		d["tokenizer.ggml.add_bos_token"] = true
		d["tokenizer.ggml.bos_token_id"] = uint32(2)
	})); err == nil {
		t.Error("accepted a different BOS that both tokenizers insert")
	}
}
