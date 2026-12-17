package main

import (
	"maps"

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
	if cfg.speculative != gpu.SpeculativeDraft || cfg.draft != (draftSettings{path: "draft.gguf", max: 5, min: 2, pMin: 0.6, layers: "auto"}) {
		t.Fatalf("parsed %q %+v", cfg.speculative, cfg.draft)
	}
	cfg, err = parse(map[string]string{"LLAMA_ARG_SPEC_DRAFT_MODEL": "d.gguf", "LLAMA_ARG_SPEC_DRAFT_N_MAX": "4"}, "--speculative", "draft")
	if err != nil || cfg.draft != (draftSettings{path: "d.gguf", max: 4, layers: "auto"}) {
		t.Fatalf("env: %+v, %v", cfg.draft, err)
	}
	// Like llama-server, a draft model alone does not draft.
	cfg, err = parse(nil, "--model-draft", "d.gguf")
	if err != nil || cfg.draft.path != "" || cfg.speculative == gpu.SpeculativeDraft || !strings.Contains(strings.Join(cfg.compatNotes, ";"), "--spec-draft-model has no effect") {
		t.Fatalf("draft without draft-simple: %q %+v %q %v", cfg.speculative, cfg.draft, cfg.compatNotes, err)
	}
	cfg, err = parse(map[string]string{"LLAMA_ARG_SPEC_DRAFT_HF_REPO": "o/d:Q4_0"}, "--spec-type", "draft-simple")
	if err != nil || cfg.draft != (draftSettings{repo: "o/d:Q4_0", max: 3, layers: "auto"}) || len(cfg.compatNotes) != 0 {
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

func TestDraftMatchesEffectiveSPMBOS(t *testing.T) {
	target := map[string]any{"tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": []any{"<unk>", "<s>"}, "tokenizer.ggml.bos_token_id": uint32(1)}
	draft := maps.Clone(target)
	draft["tokenizer.ggml.add_bos_token"] = true
	if err := draftVocabularyMatches(target, draft); err != nil {
		t.Fatal(err)
	}
	draft["tokenizer.ggml.bos_token_id"] = uint32(0)
	if err := draftVocabularyMatches(target, draft); err == nil {
		t.Fatal("ignored mismatched implicit BOS IDs")
	}
	draft["tokenizer.ggml.add_bos_token"] = false
	if err := draftVocabularyMatches(target, draft); err == nil {
		t.Fatal("ignored explicit opt-out")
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

// TestDraftPlacement accepts llama-server's draft placement options when
// they keep the draft whole on Metal, and refuses CPU placement.
func TestDraftPlacement(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		args = append([]string{"-m", "fixture.gguf", "-md", "d.gguf", "--spec-type", "draft-simple"}, args...)
		return parseSettings(args, io.Discard, func(k string) (string, bool) {
			v, ok := env[k]
			return v, ok
		})
	}
	for _, c := range []struct {
		env    map[string]string
		args   []string
		layers int
	}{
		{args: []string{"-ngld", "all"}},
		{args: []string{"--spec-draft-ngl", "auto"}},
		{args: []string{"--gpu-layers-draft", "99"}, layers: 99},
		{args: []string{"--n-gpu-layers-draft", "25"}, layers: 25},
		{env: map[string]string{"LLAMA_ARG_N_GPU_LAYERS_DRAFT": "30"}, layers: 30},
		{args: []string{"-devd", metalDeviceID}},
		{args: []string{"--device-draft", metalDeviceID, "--spec-draft-device", metalDeviceID}},
	} {
		cfg, err := parse(c.env, c.args...)
		if err != nil || cfg.draft.gpuLayers != c.layers {
			t.Errorf("%v %v: layers %d, %v", c.env, c.args, cfg.draft.gpuLayers, err)
		}
	}
	for _, args := range [][]string{
		{"-ngld", "0"},
		{"-ngld", "-1"},
		{"-ngld", "half"},
		{"-devd", "none"},
		{"-devd", "CUDA0"},
	} {
		if _, err := parse(nil, args...); err == nil {
			t.Errorf("%v accepted", args)
		}
	}
	meta := map[string]any{"general.architecture": "qwen2", "qwen2.block_count": uint32(24)}
	if err := fullOffload("--spec-draft-ngl", 24, meta); err == nil || !strings.Contains(err.Error(), "--spec-draft-ngl 24") {
		t.Errorf("24 of 24 blocks and the output layer: %v", err)
	}
	if err := fullOffload("--spec-draft-ngl", 25, meta); err != nil {
		t.Errorf("25 layers: %v", err)
	}
}

func TestDraftMicrobatch(t *testing.T) {
	for _, tc := range []struct {
		env  string
		args []string
		want int
	}{
		{"", nil, 128},
		{"64", nil, 64},
		{"64", []string{"--spec-draft-n-ubatch", "32"}, 32},
		{"64", []string{"--spec-draft-n-ubatch", "0"}, 128},
		{"", []string{"--spec-draft-n-ubatch", "2048"}, 512},
	} {
		args := append([]string{"-m", "fixture", "-md", "draft", "--spec-type", "draft-simple", "-ub", "128"}, tc.args...)
		cfg, err := parseSettings(args, io.Discard, func(k string) (string, bool) { return tc.env, k == "LLAMA_ARG_SPEC_DRAFT_N_UBATCH" && tc.env != "" })
		if err != nil {
			t.Fatal(err)
		}
		if got := cfg.draft.prefillRows(choosePrefill(nil, cfg), 2048); got != tc.want || len(cfg.compatNotes) > 0 {
			t.Errorf("%v env %s: rows=%d, notes=%v", args, tc.env, got, cfg.compatNotes)
		}
	}
	if _, err := parseSettings([]string{"-m", "fixture", "--spec-draft-n-ubatch", "-1"}, io.Discard, noEnvironment); err == nil {
		t.Fatal("accepted negative draft microbatch")
	}
}

func TestDraftMicrobatchReservation(t *testing.T) {
	target := plannerFixture(t)
	target.TrainedContext = 2048
	draft := target
	draft.StatePerStream = 0
	draft.ScratchPerRow = 1 << 20
	cfg := settings{parallel: 1, slotContext: 2048, speculative: gpu.SpeculativeDraft}
	_, full, err := reserveDraft(target, draft, cfg, 8*gib, 512, true)
	if err != nil {
		t.Fatal(err)
	}
	cfg.draft.microBatch = 64
	ctx, small, err := reserveDraft(target, draft, cfg, 8*gib, 512, true)
	if err != nil || ctx != 2048 || full-small != 448<<20 {
		t.Fatalf("context=%d saved=%d err=%v", ctx, full-small, err)
	}
	if got := cfg.draft.prefillRows(512, 32); got != 32 {
		t.Fatalf("draft context limit ignored: %d", got)
	}
}

func TestDraftKVTypes(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "target.gguf", "-md", "draft.gguf", "--spec-type", "draft-simple"}, args...), io.Discard, func(k string) (string, bool) { v, ok := env[k]; return v, ok })
	}
	for _, args := range [][]string{
		{"-ctkd", "q8_0", "-ctvd", "q8_0"},
		{"--spec-draft-type-k", "q8_0"},
		{"--spec-draft-type-v", "q8_0"},
		{"--cache-type-k-draft", "q8_0", "--cache-type-v-draft", "q8_0"},
	} {
		cfg, err := parse(nil, args...)
		if err != nil || !cfg.draft.q8KV || cfg.planning.q8KV {
			t.Errorf("%v: draft Q8=%t target Q8=%t err=%v", args, cfg.draft.q8KV, cfg.planning.q8KV, err)
		}
	}
	env := map[string]string{"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "q8_0"}
	cfg, err := parse(env)
	if err != nil || !cfg.draft.q8KV {
		t.Fatalf("draft environment: %+v, %v", cfg.draft, err)
	}
	cfg, err = parse(env, "-ctkd", "f16", "-ctvd", "f16", "--kv-type", "q8")
	if err != nil || cfg.draft.q8KV || !cfg.planning.q8KV {
		t.Fatalf("independent override: %+v, %v", cfg.draft, err)
	}
	for _, args := range [][]string{{"-ctkd", "f16", "-ctvd", "q8_0"}, {"-ctvd", "q4_0"}} {
		if _, err := parse(nil, args...); err == nil || !strings.Contains(err.Error(), "spec-draft-type") {
			t.Errorf("%v: %v", args, err)
		}
	}
}

func TestDraftQ8PageReservation(t *testing.T) {
	target := plannerFixture(t)
	target.TrainedContext = 8192
	draft := target
	draft.StatePerStream = 0
	const limit = 4097
	user := settings{parallel: 1, slotContext: limit, totalContext: limit}
	user.draft.q8KV = true
	ctx, reserved, err := reserveDraft(target, draft, user, 16*gib, 512, true)
	if err != nil || ctx != limit {
		t.Fatalf("context=%d: %v", ctx, err)
	}
	req := gpu.MetalMemoryRequest{Slots: 1, Context: ctx, ScratchRows: 512, Q8: true, Paged: true, PoolTokens: limit, Budget: reserved}
	capacity, err := draft.PlanMetalMemory(req)
	if err != nil || capacity.PoolTokens != 4128 {
		t.Fatalf("capacity=%+v: %v", capacity, err)
	}
	req.Budget--
	if _, err := draft.PlanMetalMemory(req); err == nil {
		t.Fatal("draft reservation exceeds the rounded pool and table")
	}
	user.draft.q8KV = false
	_, f16, err := reserveDraft(target, draft, user, 16*gib, 512, true)
	if err != nil || f16 <= reserved {
		t.Fatalf("F16=%d Q8=%d: %v", f16, reserved, err)
	}
	draft.SupportsPagedQ8KV = false
	user.draft.q8KV = true
	if _, _, err := reserveDraft(target, draft, user, 16*gib, 512, true); err == nil || !strings.Contains(err.Error(), "Q8") {
		t.Fatalf("unsupported draft: %v", err)
	}
}

func TestDraftPreservesTargetMinimum(t *testing.T) {
	target := plannerFixture(t)
	target.TrainedContext = 16384
	draft := target
	draft.StatePerStream = 0
	const minimum = 8192
	cfg := settings{parallel: 1, batchSize: 512, microBatch: 512, speculative: gpu.SpeculativeDraft, planning: plannerSettings{draft: &draft, fitContext: minimum}}
	for _, paged := range []bool{false, true} {
		cfg.unifiedKV = paged
		cfg.userSet = map[string]bool{"kv-unified": true}
		req := planMemoryRequest(target, cfg, 0, 1, 512, paged)
		req.Context = minimum
		targetBytes, err := target.MinimumMetalBudget(req)
		if err != nil {
			t.Fatal(err)
		}
		for _, q8 := range []bool{false, true} {
			cfg.draft.q8KV = q8
			draftReq := gpu.MetalMemoryRequest{Slots: 1, Context: 2048, ScratchRows: 512, Q8: q8, Paged: q8}
			if q8 {
				draftReq.PoolTokens = 2048
			}
			draftBytes, err := draft.MinimumMetalBudget(draftReq)
			if err != nil {
				t.Fatal(err)
			}
			budget := targetBytes + draftBytes
			ctx, reserved, err := reserveDraft(target, draft, cfg, budget, 512, paged)
			if err != nil || ctx != 2048 || reserved != draftBytes {
				t.Errorf("paged=%v draft Q8=%v: context=%d reserved=%d, want 2048 and %d: %v", paged, q8, ctx, reserved, draftBytes, err)
			}
			host := planningHost(32)
			host.HostAvailable = budget + host.PhysicalRAM/10
			plan, err := MakePlan(host, target, nil, cfg)
			if err != nil || plan.MaxContext < minimum || plan.DraftContext != 2048 {
				t.Errorf("paged=%v draft Q8=%v: target=%d draft=%d err=%v", paged, q8, plan.MaxContext, plan.DraftContext, err)
			}
		}
	}
}

func TestDraftPrefillFitsCombinedBudget(t *testing.T) {
	target := plannerFixture(t)
	target.TrainedContext = 8192
	target.ScratchPerRow = 2 << 20
	draft := target
	draft.StatePerStream = 0
	draft.ScratchPerRow = 1 << 20
	partial := &gpu.Calibration{Prompt: []gpu.PromptTiming{{Rows: 256, Prefill: 1}}}
	for _, q8 := range []bool{false, true} {
		cfg := settings{parallel: 1, batchSize: 512, totalContext: 8192, speculative: gpu.SpeculativeDraft, planning: plannerSettings{draft: &draft}, draft: draftSettings{q8KV: q8}}
		budget := func(rows, draftRows int) int64 {
			t.Helper()
			req := planMemoryRequest(target, cfg, 0, 1, rows, true)
			a, err := target.MinimumMetalBudget(req)
			if err != nil {
				t.Fatal(err)
			}
			dr := gpu.MetalMemoryRequest{Slots: 1, Context: 8192, ScratchRows: draftRows, Paged: q8, Q8: q8}
			if q8 {
				dr.PoolTokens = 8192
			}
			b, err := draft.MinimumMetalBudget(dr)
			if err != nil {
				t.Fatal(err)
			}
			return a + b
		}
		check := func(bytes int64, cal *gpu.Calibration, want int) {
			t.Helper()
			host := planningHost(32)
			host.HostAvailable = bytes + host.PhysicalRAM/10
			plan, err := MakePlan(host, target, cal, cfg)
			if want == 0 {
				if err == nil {
					t.Errorf("Q8=%v: accepted fixed prefill over budget", q8)
				}
				return
			}
			if err != nil || plan.PrefillChunk != want || plan.DraftContext != 8192 || plan.MaxContext != 8192 {
				t.Errorf("Q8=%v: prefill=%d target=%d draft=%d err=%v, want %d rows with both contexts intact", q8, plan.PrefillChunk, plan.MaxContext, plan.DraftContext, err, want)
			}
		}
		check(budget(512, 512)-1, partial, 256)
		check(budget(512, 512), partial, 512)
		check(budget(256, 256), nil, 256)
		cfg.draft.microBatch = 64
		check(budget(512, 64), partial, 512)
		check(budget(256, 64), nil, 256)
		cfg.microBatch = 512
		check(budget(256, 64), nil, 0)
	}
}
