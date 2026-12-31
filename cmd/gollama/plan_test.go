package main

import (
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

func plannerFixture(t *testing.T) gpu.ModelMemory {
	t.Helper()
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := gpu.ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	return model
}

func TestMakePlanReportsMemoryLimitedPrefill(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 8192
	cfg := settings{parallel: 1, slotContext: 8192, speculative: gpu.SpeculativeOff}
	host := planningHost(32)
	for _, rows := range []int{64, 512} {
		req := planMemoryRequest(m, cfg, 0, 1, rows, true)
		budget, err := m.MinimumMetalBudget(req)
		if err != nil {
			t.Fatal(err)
		}
		host.HostAvailable = budget + gib
		plan, err := MakePlan(host, m, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		got := slices.Contains(plan.Reasons, "memory fit reduced standalone prefill from 512 to 64 rows")
		if plan.PrefillChunk != rows || got != (rows == 64) {
			t.Fatalf("budget for %d rows: %+v", rows, plan)
		}
	}
}

func TestMakePlanModelAndHostMatrix(t *testing.T) {
	fixture := plannerFixture(t)
	for _, ram := range []int64{8, 16, 24, 32, 64, 128, 192} {
		host := planningHost(ram)
		for _, model := range []struct {
			name                     string
			weightsGiB               float64
			kvKiB, stateMiB, context int
		}{
			{"Qwen3.5-9B", 5.29, 32, 48, 262144},
			{"Qwen3.8-27B", 18.07, 64, 144, 262144},
			{"Qwen3.6-35B", 20.61, 20, 60, 262144},
			{"Phi-4-mini", 2.32, 128, 0, 131072},
			{"Qwen2.5-Coder-7B", 4.36, 56, 0, 32768},
			{"Qwen3-4B", 2.33, 144, 0, 262144},
			{"Qwen3-8B", 4.68, 144, 0, 40960},
			{"Granite-4.2-3B", 2.16, 80, 0, 131072},
		} {
			m := fixture
			m.Weights = int64(model.weightsGiB * float64(gib))
			m.MetalWeights = m.Weights
			m.FixedScratch = 128 << 20
			m.ScratchPerRow = 64 << 10
			m.StatePerStream = int64(model.stateMiB) << 20
			m.TrainedContext = model.context
			m.KVPerToken = maps.Clone(fixture.KVPerToken)
			for storage, bytes := range m.KVPerToken {
				m.KVPerToken[storage] = bytes * (int64(model.kvKiB) << 10) / fixture.KVBytes(false)
			}
			for _, profile := range []string{"balanced", "latency", "throughput", "first-response"} {
				t.Run(fmt.Sprintf("%dGiB/%s/%s", ram, model.name, profile), func(t *testing.T) {
					cfg := settings{parallel: -1, batchSize: 512, planning: plannerSettings{profile: profile}}
					budget := memoryBudget(host, m, gib)
					p, err := MakePlan(host, m, nil, cfg)
					minimum := max(m.Weights, m.MetalWeights) + m.FixedScratch + m.StatePerStream + m.KVBytes(false)*4096
					if err != nil {
						if minimum < budget || !strings.Contains(err.Error(), "more GiB") {
							t.Fatalf("unexpected fit error: %v", err)
						}
						return
					}
					if p.Capacity < 1 || p.MaxContext < 4096 || p.MaxContext > m.TrainedContext ||
						int64(p.MaxContext)*m.KVBytes(false) > p.PoolBytes {
						t.Fatalf("invalid topology: %+v", p)
					}
					activeBytes := m.Weights + m.FixedScratch + m.StatePerStream*int64(p.Capacity) +
						int64(p.PrefillChunk-1)*m.ScratchPerRow + p.PoolBytes + p.WeightCacheBytes
					if activeBytes > budget {
						t.Fatalf("plan uses %d bytes in a %d-byte budget", activeBytes, budget)
					}
					request := gpu.MetalMemoryRequest{Budget: budget, Slots: p.Capacity, Context: p.MaxContext,
						Paged: true, PoolBytes: p.PoolBytes, ScratchRows: p.PrefillChunk, WeightCacheBytes: p.WeightCacheBytes}
					if _, err := m.PlanMetalMemory(request); err != nil {
						t.Fatalf("decoder memory check disagrees: %v", err)
					}
					if (profile == "balanced" || profile == "first-response") && p.Admission.MinStreamTPS != 10 ||
						profile == "throughput" && p.Admission.MinStreamTPS != 5.3 ||
						profile == "latency" && p.Admission.MinStreamTPS <= 0 {
						t.Fatalf("wrong floor for %s: %g", profile, p.Admission.MinStreamTPS)
					}
				})
			}
		}
	}
}

func planningHost(ram int64) hwprobe.Host {
	return hwprobe.Host{GPUName: "Apple M2 Pro", GPUCores: 19, PhysicalRAM: ram * gib,
		MetalBudget: (ram * gib) * 3 / 4, HostAvailable: (ram * gib) * 7 / 8}
}

func TestMakePlanPreservesExplicitOptions(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 40960
	cfg, err := parseSettings([]string{"-m", "fixture", "-np", "4", "-c", "16384", "-ub", "256",
		"--kv-unified", "--kv-unified-per-slot", "4096", "--speculative", "off"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	p, err := MakePlan(planningHost(32), m, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.Capacity != 4 || p.Admission.Adaptive || p.MaxContext != 4096 || p.PoolTokens != 16384 ||
		p.PrefillChunk != 256 || p.TokenBudget != 256 || p.Speculation != gpu.SpeculativeOff {
		t.Fatalf("explicit options changed: %+v", p)
	}
	for _, flag := range []string{"parallel", "ctx-size", "ubatch-size", "kv-unified", "kv-unified-per-slot", "speculative"} {
		if !p.UserSet[flag] || !slices.Contains(p.Reasons, "set by --"+flag) {
			t.Errorf("missing reason for --%s: %v", flag, p.Reasons)
		}
	}
	cfg.userSet["kv-unified"] = true
	cfg.unifiedKV = false
	p, err = MakePlan(planningHost(32), m, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.PoolTokens != 0 || p.PoolBytes != 0 || p.MaxContext != 4096 {
		t.Fatalf("explicit contiguous cache ignored: %+v", p)
	}
}

func TestMakePlanChoosesMeasuredLimits(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 32768
	cfg := settings{parallel: -1, batchSize: 512}
	cal := &gpu.Calibration{
		Decode: []gpu.DecodeTiming{{Streams: 1, KVTokens: 512, Step: 32 * time.Millisecond}, {Streams: 2, KVTokens: 1024, Step: 52 * time.Millisecond}, {Streams: 4, KVTokens: 2048, Step: 54 * time.Millisecond}, {Streams: 8, KVTokens: 4096, Step: 90 * time.Millisecond}},
		Prompt: []gpu.PromptTiming{
			{Rows: 256, Prefill: time.Second},
			{Rows: 512, Prefill: 1500 * time.Millisecond},
			{Rows: 1024, Prefill: 4 * time.Second},
			{Rows: 64, Active: 2, Mixed: 190 * time.Millisecond},
			{Rows: 128, Active: 2, Mixed: 260 * time.Millisecond},
		},
		WeightCache: &gpu.WeightCacheTiming{Bytes: 64 << 20, Uncached: 1500 * time.Millisecond, Cached: time.Second},
		Speculation: []gpu.SpeculationTiming{{Streams: 1, Proposed: 8, Ordinary: 32 * time.Millisecond, Adaptive: 10 * time.Millisecond, MatchesOutput: false}},
	}
	p, err := MakePlan(planningHost(32), m, cal, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.PrefillChunk != 512 || p.PromptChunk != 64 || p.WeightCacheBytes != 64<<20 || p.Speculation != gpu.SpeculativeOff {
		t.Fatalf("did not use the verified measurements: %+v", p)
	}
	if !slices.Contains(p.Reasons, fmt.Sprintf("%d slots with %d context tokens per request using measured decode steps", p.Capacity, p.MaxContext)) {
		t.Fatalf("missing measured-cost reason: %v", p.Reasons)
	}
	cal.Prompt[3].Mixed = 500 * time.Millisecond
	cal.WeightCache.Cached = 2 * time.Second
	p, err = MakePlan(planningHost(32), m, cal, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.PromptChunk >= 64 || p.WeightCacheBytes != 0 {
		t.Fatalf("accepted a slower cache or prompt stall: %+v", p)
	}
}

func TestMakePlanQ8AndBudgetOverrides(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 65536
	cfg := settings{parallel: -1, batchSize: 512, planning: plannerSettings{q8KV: true, fitMarginMiB: 512}}
	if _, err := MakePlan(planningHost(16), m, nil, cfg); err == nil {
		t.Fatal("enabled quantized KV without an explicit option")
	}
	cfg.userSet = map[string]bool{"kv-type": true, "fit-target": true, "min-stream-tps": true}
	cfg.planning.minStreamTPS = 12
	p, err := MakePlan(planningHost(16), m, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	// Q8 pages take 34 bytes per channel where binary16 takes 64.
	if p.PoolBytes != p.PoolTokens*m.KVBytes(true) || p.Admission.MinStreamTPS != 12 || p.Capacity < 2 {
		t.Fatalf("Q8 or floor override was ignored: %+v", p)
	}
	if !strings.Contains(p.Reasons[0], "0.50 GiB memory margin") {
		t.Errorf("override margin was ignored: %v", p.Reasons)
	}
	// When memory bounds the pool, the same budget holds 1.88 times the tokens.
	tight := m
	tight.Weights = 11 * gib
	q8, err := MakePlan(planningHost(16), tight, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.planning.q8KV = false
	f16, err := MakePlan(planningHost(16), tight, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if f16.PoolBytes != f16.PoolTokens*m.KVBytes(false) || q8.PoolTokens*10 < f16.PoolTokens*18 {
		t.Fatalf("Q8 pool holds %d tokens, binary16 %d", q8.PoolTokens, f16.PoolTokens)
	}
	cfg.planning.q8KV, cfg.planning.q4Values = true, true
	mixed, err := MakePlan(planningHost(16), tight, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	// Four-bit values take 20 bytes per channel where Q8 takes 34.
	if mixed.PoolTokens*100 < q8.PoolTokens*124 || mixed.PoolTokens*100 > q8.PoolTokens*128 {
		t.Fatalf("pool with four-bit values holds %d tokens, Q8 %d", mixed.PoolTokens, q8.PoolTokens)
	}
	cfg.userSet["kv-unified"] = true
	if _, err := MakePlan(planningHost(16), m, nil, cfg); err == nil || !strings.Contains(err.Error(), "q8q4") {
		t.Fatalf("four-bit values without the shared pool: %v", err)
	}
	delete(cfg.userSet, "kv-unified")
	cfg.planning.q4Values = false
	// Without the shared pool, Q8 is the contiguous single-sequence cache.
	cfg.userSet["kv-unified"] = true
	contiguous, err := MakePlan(planningHost(16), m, nil, cfg)
	if err != nil || contiguous.PoolBytes != 0 || contiguous.Capacity != 1 || contiguous.Admission.Adaptive {
		t.Fatalf("contiguous Q8 plan: %+v, %v", contiguous, err)
	}
	cfg.parallel = 2
	if _, err := MakePlan(planningHost(16), m, nil, cfg); err == nil {
		t.Fatal("accepted multiple sequences with a contiguous Q8 KV cache")
	}
	delete(cfg.userSet, "kv-unified")
	if p, err := MakePlan(planningHost(16), m, nil, cfg); err != nil || p.Capacity != 2 || p.PoolBytes == 0 {
		t.Fatalf("Q8 pages with two sequences: %+v, %v", p, err)
	}
	cfg.parallel = 1
	cfg.planning.fitOff = true
	m.Weights = 50 * gib
	if _, err := MakePlan(planningHost(16), m, nil, cfg); err == nil || !strings.Contains(err.Error(), "more GiB") {
		t.Fatalf("unfittable explicit plan: %v", err)
	}
}

func TestMakePlanUsesHostAvailableMemory(t *testing.T) {
	m := plannerFixture(t)
	m.Weights = 6 * gib
	host := planningHost(16)
	cfg := settings{parallel: -1, batchSize: 512}
	if _, err := MakePlan(host, m, nil, cfg); err != nil {
		t.Fatal(err)
	}
	host.HostAvailable = 6 * gib
	if _, err := MakePlan(host, m, nil, cfg); err == nil || !strings.Contains(err.Error(), "more GiB") {
		t.Fatalf("the smaller free host budget did not block the plan: %v", err)
	}
}

func TestMakePlanMTPRequiresContiguousKV(t *testing.T) {
	m := plannerFixture(t)
	m.Draft = &gpu.DraftMemory{KVPerToken: maps.Clone(m.KVPerToken), StatePerStream: 1024}
	cfg := settings{parallel: 2, batchSize: 512, speculative: gpu.SpeculativeMTP,
		userSet: map[string]bool{"parallel": true, "speculative": true}}
	p, err := MakePlan(planningHost(16), m, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if p.PoolBytes != 0 || p.PoolTokens != 0 || p.Capacity != 2 || p.Speculation != gpu.SpeculativeMTP {
		t.Fatalf("invalid explicit MTP plan: %+v", p)
	}
	cfg.unifiedKV = true
	cfg.userSet["kv-unified"] = true
	if _, err := MakePlan(planningHost(16), m, nil, cfg); err == nil {
		t.Fatal("accepted explicit MTP with an explicit paged pool")
	}
}

func TestPartialPrefillGridKeepsContextAndOverrides(t *testing.T) {
	host := planningHost(32)
	model := plannerFixture(t)
	model.TrainedContext = 40960
	model.ScratchPerRow = 256 << 10
	cfg := settings{parallel: 4, batchSize: 512, planning: plannerSettings{profile: "balanced"}}
	cal := &gpu.Calibration{Decode: []gpu.DecodeTiming{{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond}}, Prompt: []gpu.PromptTiming{
		{Rows: 256, Prefill: time.Second},
		{Rows: 32, Active: 1, Mixed: 160 * time.Millisecond},
	}}
	check := func(cfg settings, want int) Plan {
		t.Helper()
		plan, err := MakePlan(host, model, cal, cfg)
		if err != nil || plan.PrefillChunk != want || plan.Capacity != 4 || plan.PromptChunk != 32 {
			t.Fatalf("want %d rows: %+v, %v", want, plan, err)
		}
		return plan
	}
	check(cfg, 512)
	auto := cfg
	auto.userSet = map[string]bool{"ubatch-size": true}
	check(auto, 512)
	explicit := cfg
	explicit.microBatch = 256
	explicit.userSet = map[string]bool{"ubatch-size": true}
	check(explicit, 256)
	host.GPUName = "Apple M1"
	check(cfg, 256)
	host.GPUName = "Apple M2 Pro"
	cal.Prompt = append(cal.Prompt, gpu.PromptTiming{Rows: 512, Prefill: 3 * time.Second})
	check(cfg, 256)
	cal.Prompt = cal.Prompt[:2]
	// Leave just enough room for a full context at the measured size.
	model.MetalWeights = 5 * gib
	model.Weights = model.MetalWeights
	model.FixedScratch = 128 << 20
	model.StatePerStream = 0
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 144 << 10
	}
	host.HostAvailable = gib + model.Weights + model.FixedScratch + 255*model.ScratchPerRow + int64(model.TrainedContext)*model.KVBytes(false) + (2 << 20)
	if got := check(cfg, 256); got.MaxContext != model.TrainedContext {
		t.Fatalf("lost trained context: %+v", got)
	}
	// With a cached pool below the trained context, a small memory gain
	// can fund the wider prefill without losing a single cached page.
	host.HostAvailable -= 512 << 20
	cached := check(cfg, 256)
	cfg.planning.calibratedPool = cached.PoolBytes
	for _, tc := range []struct {
		gain int64
		rows int
	}{{32 << 20, 256}, {128 << 20, 512}} {
		host.HostAvailable += tc.gain
		got := check(cfg, tc.rows)
		if got.PoolBytes != cached.PoolBytes || got.MaxContext != cached.MaxContext {
			t.Fatalf("gain %d changed the selected pool: %+v vs %+v", tc.gain, got, cached)
		}
		host.HostAvailable -= tc.gain
	}
	// Qwen4 gives up a little context for the wider tile, but not much.
	host.HostAvailable += 512 << 20
	cfg.planning.calibratedPool = 0
	model.DiskWeights = gib
	if got := check(cfg, 512); got.MaxContext >= model.TrainedContext || got.MaxContext < model.TrainedContext*15/16 {
		t.Fatalf("context %d with a table on disk", got.MaxContext)
	}
	scratch := model.ScratchPerRow
	model.ScratchPerRow *= 8
	host.HostAvailable += 255 * (model.ScratchPerRow - scratch)
	check(cfg, 256)
}

func TestCalibratedFixedPoolReasons(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 16384
	cfg := settings{parallel: 4, totalContext: 16384}
	cal := &gpu.Calibration{Decode: []gpu.DecodeTiming{{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond}}}
	host := planningHost(32)
	first, err := MakePlan(host, m, cal, cfg)
	if err != nil {
		t.Fatal(err)
	}
	host.HostAvailable -= gib
	host.MetalBudget -= gib
	next, err := MakePlan(host, m, cal, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if first.PoolTokens != 16384 || next.PoolTokens != first.PoolTokens || !slices.Equal(first.Reasons, next.Reasons) {
		t.Fatalf("fixed pool changed with spare memory: %v vs %v", first.Reasons, next.Reasons)
	}
}

func TestUncalibratedRecurrentStreamFloor(t *testing.T) {
	model := plannerFixture(t)
	model.MetalWeights = 5*gib + 288<<20
	model.Weights = model.MetalWeights
	model.StatePerStream = 50<<20 + 256<<10
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 32 << 10
	}
	model.TrainedContext = 8192
	cfg := settings{parallel: -1, userSet: map[string]bool{"min-stream-tps": true},
		planning: plannerSettings{minStreamTPS: 27.5}}
	policy, err := makeAdmission(planningHost(32), model, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got := slotLimit(model, policy, -1); got != 1 {
		t.Errorf("bandwidth estimate admitted %d slots, want 1", got)
	}
	if got := slotLimit(model, policy, 4); got != 4 {
		t.Errorf("explicit parallelism changed to %d", got)
	}
}

func TestPlanUsesExplicitRowBudget(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 40960
	for _, tc := range []struct {
		args          []string
		slots, budget int
	}{
		{[]string{"-b", "8"}, 8, 8},
		{[]string{"-ub", "12"}, 12, 12},
		{[]string{"-b", "8", "-ub", "16"}, 8, 8},
		{[]string{"-b", "32", "-ub", "1"}, 1, 1},
		{[]string{"-np", "16", "-ub", "8"}, 16, 8},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, noEnvironment)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := MakePlan(planningHost(32), model, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if plan.Capacity != tc.slots || plan.TokenBudget != tc.budget || plan.PrefillChunk != tc.budget || plan.PromptChunk != max(1, tc.budget-1) {
			t.Errorf("%v: unexpected plan %+v", tc.args, plan)
		}
	}
}

func TestMixedPromptLimitReservesScratch(t *testing.T) {
	for _, tc := range []struct{ budget, scratch, slots, want int }{
		{512, 256, 16, 240}, {512, 17, 16, 1},
		{8, 8, 4, 7}, {8, 9, 8, 7}, {8, 17, 16, 7}, {1, 2, 1, 1},
	} {
		if got := mixedPromptLimit(tc.budget, tc.scratch, tc.slots); got != tc.want {
			t.Errorf("%+v: got %d mixed rows", tc, got)
		}
	}
}

func TestAutomaticMicroBatchFitsTightBudget(t *testing.T) {
	model := fitModel(t)
	cfg, err := parseSettings([]string{"-m", "fixture", "-np", "1", "-c", "4096", "-ub", "0"}, io.Discard, noEnvironment)
	if err != nil {
		t.Fatal(err)
	}
	req := planMemoryRequest(model, cfg, 0, 1, 256, true)
	budget, err := model.MinimumMetalBudget(req)
	if err != nil {
		t.Fatal(err)
	}
	host := planningHost(32)
	host.HostAvailable = budget + gib
	host.MetalBudget = host.HostAvailable
	plan, err := MakePlan(host, model, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if plan.PrefillChunk != 256 || plan.MaxContext != 4096 || !plan.UserSet["ubatch-size"] {
		t.Fatalf("automatic microbatch did not shrink while preserving context and flag: %+v", plan)
	}
	cfg.microBatch = 512
	if _, err := MakePlan(host, model, nil, cfg); err == nil {
		t.Fatal("fixed microbatch silently shrank")
	}
}

func TestAutomaticMicroBatchHonorsBatchLimit(t *testing.T) {
	cal := &gpu.Calibration{Prompt: []gpu.PromptTiming{
		{Rows: 256, Prefill: time.Second},
		{Rows: 1024, Prefill: 2 * time.Second},
	}}
	for _, tc := range []struct {
		args         []string
		budget, rows int
	}{
		{nil, 0, 1024},
		{[]string{"-b", "384"}, 384, 256},
		{[]string{"-ub", "128"}, 128, 128},
	} {
		cfg, err := parseSettings(append([]string{"-m", "fixture"}, tc.args...), io.Discard, func(k string) (string, bool) {
			return "0", k == "LLAMA_ARG_UBATCH"
		})
		if err != nil {
			t.Fatal(err)
		}
		if !cfg.userSet["ubatch-size"] || cfg.explicitTokenBudget() != tc.budget || choosePrefill(cal, cfg) != tc.rows {
			t.Fatalf("%v: user-set=%v budget=%d prefill=%d, want explicit microbatch, budget=%d prefill=%d", tc.args, cfg.userSet, cfg.explicitTokenBudget(), choosePrefill(cal, cfg), tc.budget, tc.rows)
		}
	}
}

func TestDensePromptFallback(t *testing.T) {
	policy := AdmissionPolicy{StallBudget: 200 * time.Millisecond, cost: gpu.FitDecodeCost(nil, 4e6, 100)}
	for _, tc := range []struct{ slots, context, limit, want int }{
		{4, 2048, 512, 112}, {8, 2048, 112, 112}, {4, 2048, 111, 32},
		{4, 64, 512, 32}, {4, 2048, 15, 15}, {128, 2048, 512, 32},
	} {
		got, reason := densePromptFallback(policy, tc.slots, tc.context, tc.limit)
		if got != tc.want || reason == "" {
			t.Errorf("%+v: %d rows, %s", tc, got, reason)
		}
	}
	policy.StallBudget = 100 * time.Millisecond
	if got, _ := densePromptFallback(policy, 4, 2048, 512); got != defaultPromptChunk {
		t.Fatalf("tight stall budget allowed %d rows", got)
	}
}

func TestMixedProbeRespectsStallBudget(t *testing.T) {
	policy := AdmissionPolicy{StallBudget: 200 * time.Millisecond}
	cal := &gpu.Calibration{Prompt: []gpu.PromptTiming{
		{Rows: 256, Active: 1, Prefill: 390 * time.Millisecond, Mixed: 405 * time.Millisecond},
		{Rows: 56, Active: 1, Mixed: 170 * time.Millisecond},
	}}
	if got, _ := choosePromptChunk(cal, policy, 2, 512); got != 56 {
		t.Fatalf("measured width %d, want 56", got)
	}
	if got, _ := choosePromptChunk(cal, policy, 2, 40); got != defaultPromptChunk {
		t.Fatalf("scratch limit allowed %d rows", got)
	}
	policy.StallBudget = 150 * time.Millisecond
	if got, _ := choosePromptChunk(cal, policy, 2, 512); got != defaultPromptChunk {
		t.Fatalf("stall budget allowed %d rows", got)
	}
}

func TestPlanPreservesMeasuredMixedRows(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 2048
	cfg := settings{parallel: 4, batchSize: 512, planning: plannerSettings{denseTiles: true, calibrate: calibrationOff}}
	check := func(cal *gpu.Calibration, want int) {
		t.Helper()
		plan, err := MakePlan(planningHost(32), model, cal, cfg)
		if err != nil || plan.PromptChunk != want {
			t.Fatalf("want %d rows, plan %+v, error %v", want, plan, err)
		}
	}
	check(nil, 112)
	check(&gpu.Calibration{Prompt: []gpu.PromptTiming{{Rows: 48, Active: 1, Mixed: 100 * time.Millisecond}}}, 48)
	cfg.planning.calibrate = calibrationAuto
	check(nil, defaultPromptChunk)
	cfg.planning.calibrate = calibrationOff
	cfg.planning.denseTiles = false
	check(nil, defaultPromptChunk)
}

// A 27B checkpoint takes about 19 GiB with its state. On a 32 GiB Mac it
// fits the 24 GiB Metal working set and 21.6 GiB of reclaimable host memory
// with llama.cpp's 1 GiB default margin. A tenth of physical memory on top
// of either limit refused it although llama.cpp serves it.
func TestMakePlanKeepsOneGiBMargin(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 40960
	m.Weights, m.MetalWeights = 19*gib, 19*gib
	host := planningHost(32)
	host.HostAvailable = 21*gib + 600<<20
	cfg := settings{parallel: 1, batchSize: 512, slotContext: 4096}
	p, err := MakePlan(host, m, nil, cfg)
	if err != nil {
		t.Fatalf("27B weights did not fit: %v", err)
	}
	if p.MaxContext < 4096 || !strings.Contains(p.Reasons[0], "1.00 GiB memory margin") {
		t.Fatalf("plan %+v", p)
	}
	host.HostAvailable = 19 * gib
	if _, err := MakePlan(host, m, nil, cfg); err == nil {
		t.Fatal("plan ignored reclaimable host memory")
	}
	host.HostAvailable = 30 * gib
	host.MetalBudget = 19 * gib
	if _, err := MakePlan(host, m, nil, cfg); err == nil {
		t.Fatal("plan ignored the Metal working set")
	}
}

func TestStreamedMLAPrefillFitsFixedCapacity(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 16384
	model.ScratchPerRow = 256 << 10
	model.StreamedMLAWorkspace = 160 << 20
	host := planningHost(32)
	cfg := settings{parallel: 1, totalContext: 8192, batchSize: 512, fastCachedAttention: true}
	check := func(cfg settings, cal *gpu.Calibration, want int) Plan {
		t.Helper()
		p, err := MakePlan(host, model, cal, cfg)
		if err != nil || p.PrefillChunk != want {
			t.Fatalf("want %d rows: %+v, %v", want, p, err)
		}
		return p
	}
	wide := check(cfg, nil, 2048)
	if wide.TokenBudget != 2048 || wide.Capacity != 1 || wide.MaxContext != 8192 {
		t.Fatalf("wide prefill plan: %+v", wide)
	}
	mixed := &gpu.Calibration{Prompt: []gpu.PromptTiming{{Rows: 32, Active: 1, Mixed: time.Millisecond}}}
	check(cfg, mixed, 2048)
	short := cfg
	short.totalContext = 1024
	check(short, nil, 512)
	measured := &gpu.Calibration{Prompt: []gpu.PromptTiming{{Rows: 512, Prefill: time.Second}}}
	check(cfg, measured, 512)
	explicit := cfg
	explicit.userSet = map[string]bool{"batch-size": true}
	check(explicit, nil, 512)
	explicit.microBatch = 128
	check(explicit, nil, 128)
	exact := cfg
	exact.fastCachedAttention = false
	check(exact, nil, 512)
	other := cfg
	other.parallel = 2
	check(other, nil, 512)
	host.GPUName = "Apple M1"
	check(cfg, nil, 512)
	host.GPUName = "Apple M2 Pro"
	model.StreamedMLAWorkspace = 0
	check(cfg, nil, 512)
	model.StreamedMLAWorkspace = 160 << 20
	minimum, err := model.MinimumMetalBudget(gpu.MetalMemoryRequest{
		Slots: 1, Context: wide.MaxContext, Paged: true, PoolBytes: wide.PoolBytes, ScratchRows: 2048,
	})
	if err != nil {
		t.Fatal(err)
	}
	host.HostAvailable = gib + minimum + model.StreamedMLAWorkspace - 1
	narrow := check(cfg, nil, 512)
	host.HostAvailable++
	fitted := check(cfg, nil, 2048)
	mixed.WeightCache = &gpu.WeightCacheTiming{Bytes: 32 << 20, Cached: time.Second, Uncached: 2 * time.Second}
	if preserved := check(cfg, mixed, 512); preserved.WeightCacheBytes != mixed.WeightCache.Bytes {
		t.Fatalf("lost measured weight cache: %+v", preserved)
	}
	if narrow.PoolBytes != wide.PoolBytes || fitted.PoolBytes != wide.PoolBytes || narrow.MaxContext != wide.MaxContext {
		t.Fatalf("changed KV capacity: narrow %+v, wide %+v", narrow, fitted)
	}
}

func TestMakePlanMergesExperts(t *testing.T) {
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := gpu.ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	if model.MergedExpertRow == 0 || plannerFixture(t).MergedExpertRow != 0 {
		t.Fatalf("merged expert storage: %d bytes per row", model.MergedExpertRow)
	}
	model.TrainedContext = 8192
	model.MergedExpertRow = 64 << 10 // 128 MiB in total, more than a page of KV
	wide := &gpu.Calibration{Prompt: []gpu.PromptTiming{
		{Rows: 512, Prefill: 800 * time.Millisecond}, {Rows: 1024, Prefill: 1500 * time.Millisecond},
	}}
	base := settings{parallel: 1, slotContext: 8192, speculative: gpu.SpeculativeOff}
	with := func(change func(*settings)) settings {
		cfg := base
		cfg.userSet = map[string]bool{}
		change(&cfg)
		return cfg
	}
	t.Run("MLX4 standalone width", func(t *testing.T) {
		cfg := base
		cfg.parallel = 8
		measured := &gpu.Calibration{Prompt: []gpu.PromptTiming{
			{Rows: 512, Prefill: 674 * time.Millisecond},
			{Rows: 56, Active: 1, Mixed: 159 * time.Millisecond},
		}}
		for _, tc := range []struct {
			name             string
			cal              *gpu.Calibration
			mlx              bool
			microBatch, want int
		}{
			{"wide", measured, true, 0, 256},
			{"fallback", nil, true, 0, 0},
			{"other weights", measured, false, 0, 0},
			{"explicit width", measured, true, 512, 0},
		} {
			cfg.planning.mlx4Experts = tc.mlx
			cfg.microBatch, cfg.batchSize = tc.microBatch, 2048
			plan, err := MakePlan(planningHost(32), model, tc.cal, cfg)
			if err != nil {
				t.Fatal(err)
			}
			config := plannedSchedulerConfig(cfg, plan)
			if config.PrefillBatch != 512 || config.SoloPrefillBatch != tc.want {
				t.Errorf("%s: batch %d solo %d, want 512 and %d", tc.name, config.PrefillBatch, config.SoloPrefillBatch, tc.want)
			}
		}
	})
	for name, tc := range map[string]struct {
		cfg           settings
		cal           *gpu.Calibration
		merged, chunk int
	}{
		"default":    {base, nil, 2048, 512},
		"calibrated": {base, wide, 2048, 512},
		"batch":      {with(func(c *settings) { c.batchSize = 1024; c.userSet["batch-size"] = true }), nil, 0, 512},
		"ubatch":     {with(func(c *settings) { c.microBatch = 1024; c.batchSize = 2048; c.userSet["ubatch-size"] = true }), nil, 0, 1024},
		"lora":       {with(func(c *settings) { c.lora = []serve.LoRAAdapter{{Path: "a.gguf", Scale: 1}} }), nil, 0, 512},
		"contiguous": {with(func(c *settings) { c.userSet["kv-unified"] = true }), nil, 0, 512},
	} {
		plan, err := MakePlan(planningHost(32), model, tc.cal, tc.cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if plan.MergedPrefill != tc.merged || plan.PrefillChunk != tc.chunk {
			t.Errorf("%s: merged %d in chunks of %d, want %d in %d", name, plan.MergedPrefill, plan.PrefillChunk, tc.merged, tc.chunk)
		}
		if config := plannedSchedulerConfig(tc.cfg, plan); config.MergedPrefill != tc.merged {
			t.Errorf("%s: the scheduler merges %d rows", name, config.MergedPrefill)
		}
	}

	// Give the storage up when only the ordinary prefill fits.
	budget, err := model.MinimumMetalBudget(planMemoryRequest(model, base, 0, 1, 512, true))
	if err != nil {
		t.Fatal(err)
	}
	extra := 2048 * model.MergedExpertRow
	for _, spare := range []int64{0, extra - 1, extra} {
		host := planningHost(32)
		host.HostAvailable = budget + spare + gib
		plan, err := MakePlan(host, model, nil, base)
		if err != nil {
			t.Fatal(err)
		}
		if merged := plan.MergedPrefill > 0; merged != (spare == extra) || plan.PrefillChunk != 512 {
			t.Errorf("%d spare bytes: merged=%v, chunk %d", spare, merged, plan.PrefillChunk)
		}
	}
}

func TestMakePlanScreensOutputHead(t *testing.T) {
	model := plannerFixture(t)
	if model.HeadScreen != 0 {
		t.Fatalf("a Q8_0 head asks for %d bytes", model.HeadScreen)
	}
	model.TrainedContext = 8192
	model.HeadScreen = 128 << 20
	base := settings{parallel: 1, slotContext: 8192, speculative: gpu.SpeculativeOff, headScreen: true}
	off, contiguous, mtp := base, base, base
	off.headScreen = false
	contiguous.userSet = map[string]bool{"kv-unified": true}
	mtp.speculative = gpu.SpeculativeMTP
	model.Draft = &gpu.DraftMemory{KVPerToken: model.KVPerToken}
	for name, tc := range map[string]struct {
		cfg  settings
		want bool
	}{"default": {base, true}, "off": {off, false}, "contiguous": {contiguous, false}, "mtp": {mtp, true}} {
		plan, err := MakePlan(planningHost(32), model, nil, tc.cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if plan.HeadScreen != tc.want {
			t.Errorf("%s: screens the head: %v, want %v", name, plan.HeadScreen, tc.want)
		}
	}
	// The ordinary plan has priority on a full machine.
	budget, err := model.MinimumMetalBudget(planMemoryRequest(model, base, 0, 1, 512, true))
	if err != nil {
		t.Fatal(err)
	}
	for _, spare := range []int64{0, model.HeadScreen - 1, model.HeadScreen} {
		host := planningHost(32)
		host.HostAvailable = budget + spare + gib
		with, err := MakePlan(host, model, nil, base)
		if err != nil {
			t.Fatal(err)
		}
		without, err := MakePlan(host, model, nil, off)
		if err != nil {
			t.Fatal(err)
		}
		if with.HeadScreen != (spare == model.HeadScreen) || with.MaxContext != without.MaxContext ||
			with.PrefillChunk != without.PrefillChunk || with.Capacity != without.Capacity {
			t.Errorf("%d spare bytes: %+v, without %+v", spare, with, without)
		}
	}
	// The prompt cache may shrink by an eighth, but not by more.
	base.parallel = 4
	request := planMemoryRequest(model, base, 0, 4, 512, true)
	request.PoolTokens = 3 * 8192 // less than the four slots could use
	if budget, err = model.MinimumMetalBudget(request); err != nil {
		t.Fatal(err)
	}
	pool := request.PoolTokens * model.KVBytes(false)
	for _, share := range []int64{16, 4} {
		model.HeadScreen = pool / share
		host := planningHost(32)
		host.HostAvailable = budget + gib
		plan, err := MakePlan(host, model, nil, base)
		if err != nil {
			t.Fatal(err)
		}
		if plan.HeadScreen != (share == 16) || plan.PoolBytes < pool*7/8 || plan.Capacity != 4 {
			t.Errorf("1/%d of the pool: %+v", share, plan)
		}
	}
	// An automatic context must not shrink either.
	auto := settings{parallel: 1, speculative: gpu.SpeculativeOff, headScreen: true}
	model.TrainedContext = 1 << 20
	model.HeadScreen = pool / 16
	host := planningHost(32)
	host.HostAvailable = budget + gib
	plan, err := MakePlan(host, model, nil, auto)
	if err != nil {
		t.Fatal(err)
	}
	if plan.HeadScreen || plan.MaxContext >= model.TrainedContext {
		t.Errorf("automatic context: %+v", plan)
	}
}
