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
	if cfg.speculative != gpu.SpeculativeDraft || cfg.draft != (draftSettings{path: "draft.gguf", max: 5, min: 2, pMin: 0.6}) {
		t.Fatalf("parsed %q %+v", cfg.speculative, cfg.draft)
	}
	cfg, err = parse(map[string]string{"LLAMA_ARG_SPEC_DRAFT_MODEL": "d.gguf", "LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}, "--speculative", "draft")
	if err != nil || cfg.draft != (draftSettings{path: "d.gguf", max: 4}) {
		t.Fatalf("env: %+v, %v", cfg.draft, err)
	}
	// Like llama-server, a draft model alone does not draft.
	cfg, err = parse(nil, "--model-draft", "d.gguf")
	if err != nil || cfg.draft.path != "" || cfg.speculative == gpu.SpeculativeDraft || !strings.Contains(strings.Join(cfg.compatNotes, ";"), "--spec-draft-model has no effect") {
		t.Fatalf("draft without draft-simple: %q %+v %q %v", cfg.speculative, cfg.draft, cfg.compatNotes, err)
	}
	cfg, err = parse(map[string]string{"LLAMA_ARG_SPEC_DRAFT_HF_REPO": "o/d:Q4_0"}, "--spec-type", "draft-simple")
	if err != nil || cfg.draft != (draftSettings{repo: "o/d:Q4_0", max: 3}) || len(cfg.compatNotes) != 0 {
		t.Fatalf("draft repo: %+v %q, %v", cfg.draft, cfg.compatNotes, err)
	}
	for _, flag := range []string{"-hfd", "-hfrd", "--hf-repo-draft", "--spec-draft-hf"} {
		got, err := parse(nil, flag, "o/d:Q4_K_M", "--offline", "--spec-type", "draft-simple")
		if err != nil || got.draft.repo != "o/d:Q4_K_M" || !got.modelSource.Offline {
			t.Errorf("%s: draft %+v, %v", flag, got.draft, err)
		}
	}
	if cfg, err = parse(nil, "-hfd", "o/d"); err != nil || cfg.draft.repo != "" || !strings.Contains(strings.Join(cfg.compatNotes, ";"), "--spec-draft-hf has no effect") {
		t.Fatalf("draft repo without draft-simple: %+v, %v", cfg.draft, err)
	}
	for _, args := range [][]string{
		{"--spec-type", "draft-simple"},
		{"-md", "d.gguf", "-hfd", "o/d", "--spec-type", "draft-simple"},
		{"-hfd", "not-a-repo", "--spec-type", "draft-simple"},
		{"-md", "d.gguf", "--spec-type", "draft-simple", "--spec-draft-p-min", "NaN"},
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
		// As llama.cpp, the target may have the padding: Qwen2.5-Coder 7B
		// has 152064 IDs, its 0.5B draft 151936.
		"target padded": same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(9, "t") }),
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
		"empty":      same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = []any{} }),
		"far larger": same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(200, "x") }),
	} {
		if err := draftVocabularyMatches(target, draft); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	big := same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(200, "x") })
	if err := draftVocabularyMatches(big, same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(72, "t") })); err != nil {
		t.Errorf("draft 128 IDs smaller: %v", err)
	}
	if err := draftVocabularyMatches(big, same(func(d map[string]any) { d["tokenizer.ggml.tokens"] = tokens(71, "t") })); err == nil {
		t.Error("accepted a draft 129 IDs smaller")
	}
	bos := same(func(d map[string]any) { d["tokenizer.ggml.add_bos_token"] = true })
	if err := draftVocabularyMatches(bos, same(func(d map[string]any) {
		d["tokenizer.ggml.add_bos_token"] = true
		d["tokenizer.ggml.bos_token_id"] = uint32(2)
	})); err == nil {
		t.Error("accepted a different BOS that both tokenizers insert")
	}
}

func TestDraftMemoryReservation(t *testing.T) {
	target := plannerFixture(t)
	draft := target
	draft.StatePerStream = 0
	draft.TrainedContext = 8192
	target.TrainedContext = 16384
	target.Weights = 4 * gib
	draft.Weights = 2 * gib
	user := settings{parallel: 4, totalContext: 8192, slotContext: 2048, speculative: gpu.SpeculativeDraft}
	user.planning.draft = &draft
	plan, err := MakePlan(planningHost(32), target, nil, user)
	if err != nil {
		t.Fatal(err)
	}
	if plan.Capacity != 4 || plan.DraftContext != 2048 {
		t.Fatalf("target slots %d draft context %d", plan.Capacity, plan.DraftContext)
	}
	ctx, bytes, err := reserveDraft(target, draft, user, 16*gib, 512, true)
	if err != nil || ctx != 2048 {
		t.Fatalf("draft context %d: %v", ctx, err)
	}
	req := gpu.MetalMemoryRequest{Slots: 1, Context: ctx, ScratchRows: 512, Budget: bytes}
	if _, err := draft.PlanMetalMemory(req); err != nil {
		t.Fatal(err)
	}
	req.Budget--
	if _, err := draft.PlanMetalMemory(req); err == nil {
		t.Error("draft reservation exceeds one slot")
	}
	if _, _, err := reserveDraft(target, draft, user, 5*gib, 512, true); err == nil {
		t.Fatal("accepted overcommitted target and draft")
	}
	draft.TrainedContext = 1024
	plan, err = MakePlan(planningHost(32), target, nil, user)
	if err != nil || plan.DraftContext != 1024 || plan.MaxContext != 2048 {
		t.Fatalf("short draft limited target: %d %d %v", plan.DraftContext, plan.MaxContext, err)
	}
	draft.StatePerStream = 1024
	if _, err := MakePlan(planningHost(32), target, nil, user); err == nil {
		t.Error("accepted a recurrent draft")
	}
}
