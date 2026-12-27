package main

import (
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"

	"github.com/jxsl13/goai/internal/hwprobe"
)

func TestStartupRefreshMemoryUsesLiveAllocation(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 40960
	model.Weights, model.MetalWeights = 6*gib, 6*gib
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 128 << 10
	}
	host := planningHost(32)
	host.GPUUtilization = 1
	cfg := settings{parallel: 4, batchSize: 512, slotContext: 4096}
	original, err := MakePlan(host, model, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	startup := startupPlan{Plan: original, Host: host, Model: model}
	current := host
	current.MetalAllocated = 16 * gib
	current.HostAvailable -= 3 * gib
	current.GPUUtilization = 96
	current.Thermal = hwprobe.ThermalFair
	if err := startup.refreshMemory(current, cfg); err != nil {
		t.Fatal(err)
	}
	if startup.Plan.PoolBytes >= original.PoolBytes || startup.Plan.Capacity != 4 || startup.Plan.MaxContext != 4096 {
		t.Fatalf("replanned allocation %+v, original %+v", startup.Plan, original)
	}
	if startup.Host.MetalAllocated != current.MetalAllocated || startup.Host.HostAvailable != current.HostAvailable ||
		startup.Host.GPUUtilization != 1 || startup.Host.Thermal != host.Thermal {
		t.Fatalf("refreshed memory changed the pre-calibration host identity: %+v", startup.Host)
	}
}

func TestCalibrationProbeFitsLongAnchorAndShortGrid(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 262144
	perToken := model.KVBytes(false)
	plan := Plan{Capacity: 128, MaxContext: 40960, PoolTokens: 100000, PoolBytes: 100000 * perToken}
	got, err := calibrationProbePlan(plan, model, settings{}, 32*gib)
	if err != nil {
		t.Fatal(err)
	}
	if got.Capacity != 64 || got.MaxContext != 16416 || got.PoolBytes != (plan.PoolTokens-int64(plan.MaxContext))*perToken {
		t.Fatalf("unexpected calibration pool: %+v", got)
	}
	for _, tc := range []struct{ slots, context, pool, wantContext, wantPool int }{
		{1, 262144, 262144, 16416, 16416}, // A single serving slot has no spare pages.
		{128, 40960, 40960, 16416, 34816},
		{32, 40960, 40960, 16416, 17408},
		{17, 4096, 10240, 4096, 9248},
		{64, 32768, 32768, 16416, 32768},
		{1, 4096, 4096, 4096, 4096},
		{16, 4096, 8192, 4096, 8192}, // Short grid capped by the serving pool.
		{16, 4096, 10240, 4096, 8704},
		{1, 512, 512, 512, 512},
	} {
		pool := int64(tc.pool)
		plan := Plan{Capacity: tc.slots, MaxContext: tc.context, PoolTokens: pool, PoolBytes: pool * perToken}
		got, err := calibrationProbePlan(plan, model, settings{}, 32*gib)
		if err != nil {
			t.Fatal(err)
		}
		if got.MaxContext != tc.wantContext || got.PoolTokens != int64(tc.wantPool) || got.PoolBytes != int64(tc.wantPool)*perToken {
			t.Fatalf("slots=%d context=%d: probe context=%d pool=%d", tc.slots, tc.context, got.MaxContext, got.PoolBytes/perToken)
		}
	}
}

func TestPlanDoesNotSuggestQ8ForUnfittableWeights(t *testing.T) {
	model := plannerFixture(t)
	model.Weights, model.MetalWeights = 17*gib, 17*gib
	cfg := settings{parallel: 1, batchSize: 512, slotContext: 128}
	_, err := MakePlan(planningHost(16), model, nil, cfg)
	if err == nil || strings.Contains(err.Error(), "--kv-type q8") {
		t.Fatalf("want a weight-budget error without a Q8 hint, got %v", err)
	}
}

func TestMeasuredConcurrencyIgnoresUnverifiedWidths(t *testing.T) {
	sample := gpu.DecodeTiming{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond}
	estimate := gpu.DecodeTiming{Streams: 4, KVTokens: 2048, Step: 32 * time.Millisecond, Estimated: true}
	cal := &gpu.Calibration{Decode: []gpu.DecodeTiming{sample, estimate}}
	if got := measuredConcurrency(cal, nil); got != 1 {
		t.Fatal("single-stream calibration treated estimates as observed concurrency")
	}
	cal.Decode[1].Estimated = false
	if got := measuredConcurrency(cal, nil); got != 4 {
		t.Fatal("measured multi-stream calibration was ignored")
	}
	observed := []decodeObservation{{Streams: 2, KVTokens: 1024, Step: 54 * time.Millisecond, Samples: matureDecodeSamples}}
	if got := measuredConcurrency(nil, observed); got != 2 {
		t.Fatal("mature serving observations were ignored")
	}
}

func TestRefreshAfterCalibrationWaitsForTransientMemory(t *testing.T) {
	host := planningHost(32)
	model := plannerFixture(t)
	model.TrainedContext = 40960
	model.Weights = 6 * gib
	model.MetalWeights = model.Weights
	start := startupPlan{Host: host, Model: model}
	cfg := settings{parallel: -1, batchSize: 512}
	calls := 0
	probe := func() (hwprobe.Host, error) {
		calls++
		sample := host
		if calls == 1 {
			sample.HostAvailable = 5 * gib
		}
		return sample, nil
	}
	if err := start.refreshAfterCalibration(t.Context(), cfg, time.Time{}, probe); err != nil {
		t.Fatal(err)
	}
	if calls != 2 || start.Plan.MaxContext < 4096 || start.Host.HostAvailable != host.HostAvailable {
		t.Fatalf("recovered plan = %+v after %d probes", start.Plan, calls)
	}
}

func TestRefreshAfterCalibrationRechecksSmallerFit(t *testing.T) {
	host := planningHost(32)
	model := plannerFixture(t)
	model.TrainedContext = 262144
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 32 << 10
	}
	model.Weights = 6 * gib
	model.MetalWeights = model.Weights
	cfg := settings{parallel: 4, batchSize: 512}
	start := startupPlan{Host: host, Model: model}
	if err := start.refreshMemory(host, cfg); err != nil {
		t.Fatal(err)
	}
	before := start.Plan
	low := host
	low.HostAvailable = 10 * gib
	calls := 0
	probe := func() (hwprobe.Host, error) {
		calls++
		if calls == 1 {
			return low, nil
		}
		return host, nil
	}
	if err := start.refreshAfterCalibration(t.Context(), cfg, time.Time{}, probe); err != nil {
		t.Fatal(err)
	}
	if calls != 1 || start.Plan.PoolTokens >= before.PoolTokens || start.Host.HostAvailable != low.HostAvailable {
		t.Fatalf("expired budget should use the current smaller pool: %d calls, %d vs %d tokens", calls, start.Plan.PoolTokens, before.PoolTokens)
	}
	start.Plan = before
	start.Host = host
	calls = 0
	if err := start.refreshAfterCalibration(t.Context(), cfg, time.Now().Add(time.Second), probe); err != nil {
		t.Fatal(err)
	}
	if calls != 2 || start.Plan.PoolTokens != before.PoolTokens || start.Host.HostAvailable != host.HostAvailable {
		t.Fatalf("did not recover the available capacity: %d calls, %d vs %d tokens", calls, start.Plan.PoolTokens, before.PoolTokens)
	}
}

func TestCalibratedPoolTracksLiveMemory(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 262144
	model.Weights, model.MetalWeights = 5*gib, 5*gib
	model.FixedScratch, model.ScratchPerRow, model.StatePerStream = 0, 0, 0
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 32 << 10
	}
	host := planningHost(32)
	host.HostAvailable = gib + 11*gib
	cfg := settings{parallel: 4, batchSize: 512, planning: plannerSettings{profile: "balanced"}}
	cal := &gpu.Calibration{Duration: time.Second, Decode: []gpu.DecodeTiming{{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond}}}
	plan := func(h hwprobe.Host, user settings) Plan {
		t.Helper()
		p, err := MakePlan(h, model, cal, user)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	fresh := plan(host, cfg)
	cfg.planning.calibratedPool = fresh.PoolBytes
	if fresh.PoolBytes == 0 || fresh.MaxContext >= model.TrainedContext {
		t.Fatalf("expected a memory-limited pool: %+v", fresh)
	}
	for _, gain := range []int64{64 << 20, 512 << 20, 900 << 20} {
		h := host
		h.HostAvailable += gain
		cached := plan(h, cfg)
		if !reflect.DeepEqual(cached, fresh) {
			t.Fatalf("gain %d changed the plan: %+v vs %+v", gain, cached, fresh)
		}
	}
	for _, change := range []int64{-gib, gib + 1<<20} {
		h := host
		h.HostAvailable += change
		live := cfg
		live.planning.calibratedPool = 0
		got, want := plan(h, cfg), plan(h, live)
		if got.PoolBytes == fresh.PoolBytes || !reflect.DeepEqual(got, want) {
			t.Fatalf("change %d: got %+v, want live fit %+v", change, got, want)
		}
	}
	h := host
	h.HostAvailable += 512 << 20
	live := cfg
	live.planning.calibratedPool = 0
	larger := plan(h, live)
	if larger.PoolBytes <= fresh.PoolBytes {
		t.Fatal("fixture did not grow")
	}
	// A new full context wins even when the gain is small.
	model.TrainedContext = larger.MaxContext
	if got := plan(h, cfg); got.MaxContext != model.TrainedContext {
		t.Fatalf("lost trained context: %+v", got)
	}
	model.TrainedContext = 262144
	// An explicit capacity must bypass the cached preference.
	explicit := cfg
	explicit.totalContext = larger.MaxContext
	explicit.userSet = map[string]bool{"ctx-size": true}
	if got := plan(h, explicit); got.MaxContext != explicit.totalContext {
		t.Fatalf("lost --ctx-size: %+v", got)
	}
	explicit = cfg
	explicit.kvPoolBytes = larger.PoolBytes
	if got := plan(h, explicit); got.PoolBytes != explicit.kvPoolBytes {
		t.Fatalf("lost explicit KV budget: %+v", got)
	}
	for _, override := range []func(*settings){
		func(c *settings) { c.planning.fitContext = 8192 },
		func(c *settings) {
			c.userSet = map[string]bool{"fit-target": true}
			c.planning.fitMarginMiB = 2048
		},
		func(c *settings) { c.slotContext = 8192 },
	} {
		explicit = cfg
		override(&explicit)
		uncached := explicit
		uncached.planning.calibratedPool = 0
		if !reflect.DeepEqual(plan(h, explicit), plan(h, uncached)) {
			t.Fatal("cached pool changed an explicit fit")
		}
	}
	// A malformed partial-page size cannot control serving capacity.
	cfg.planning.calibratedPool++
	if got := plan(h, cfg); got.PoolBytes != larger.PoolBytes {
		t.Fatalf("accepted partial-page cache: %+v", got)
	}
}

func TestRecoveredPoolToleratesSmallMemoryDrops(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 262144
	m.Weights, m.MetalWeights = 5*gib, 5*gib
	m.FixedScratch, m.ScratchPerRow, m.StatePerStream = 0, 0, 0
	for storage := range m.KVPerToken {
		m.KVPerToken[storage] = 32 << 10
	}
	host := planningHost(32)
	host.HostAvailable = gib + 14*gib + (160 << 20)
	cfg := settings{parallel: 4, batchSize: 512, planning: plannerSettings{calibratedPool: 4 * gib}}
	cal := &gpu.Calibration{Decode: []gpu.DecodeTiming{{Streams: 1, KVTokens: 512, Step: 30 * time.Millisecond}}}
	roomy := planningHost(32)
	unlimited, err := MakePlan(roomy, m, cal, cfg)
	if err != nil || unlimited.PoolBytes != 11*gib {
		t.Fatalf("recovery reduced an unconstrained pool: %+v, %v", unlimited, err)
	}
	p, err := MakePlan(host, m, cal, cfg)
	if err != nil || p.MaxContext != m.TrainedContext || p.PoolBytes <= 8*gib || p.PoolBytes%(256<<20) != 0 {
		t.Fatalf("recovered %+v, %v", p, err)
	}
	cfg.planning.calibratedPool = p.PoolBytes
	host.HostAvailable -= 64 << 20
	got, err := MakePlan(host, m, cal, cfg)
	if err != nil || !reflect.DeepEqual(got, p) {
		t.Fatalf("small memory drop changed plan: %+v vs %+v, %v", p, got, err)
	}
	host.HostAvailable -= gib
	got, err = MakePlan(host, m, cal, cfg)
	if err != nil || got.PoolBytes >= p.PoolBytes {
		t.Fatalf("retained unsafe pool %+v, %v", got, err)
	}
}

// Three cached starts of Qwen3.5-9B found slightly less memory than the
// calibration run and got three plans.
func TestCalibratedPoolSettlesAfterSmallDrop(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 262144
	for k := range m.KVPerToken {
		m.KVPerToken[k] = 32 << 10
	}
	for _, starts := range [][]int64{
		{549760, 548416, 548896, 550400, 547200},
		{548416, 549760, 548896, 547200}, // the usual headroom would cost the second full request
	} {
		testPoolSettles(t, m, starts)
	}
}

func testPoolSettles(t *testing.T, m gpu.ModelMemory, starts []int64) {
	t.Helper()
	_, saved := livePoolFit(t, m, 551296)
	var settled gpu.MetalMemoryCapacity
	for i, tokens := range starts {
		req, fit := livePoolFit(t, m, tokens)
		got := stablePool(m, req, fit, saved.PoolBytes)
		if got.PoolBytes > fit.PoolBytes || got.Context != m.TrainedContext || got.PoolTokens < 2*int64(m.TrainedContext) {
			t.Fatalf("start %d: %+v with room for %+v", i, got, fit)
		}
		if i == 0 {
			settled = got
		}
		if got != settled {
			t.Errorf("start %d changed the pool from %+v to %+v", i, settled, got)
		}
		saved = got
	}
	// Another program took much more. Use what is left without headroom.
	req, fit := livePoolFit(t, m, 400000)
	if got := stablePool(m, req, fit, saved.PoolBytes); got != fit {
		t.Errorf("large drop: %+v, want %+v", got, fit)
	}
}

// A brief increase in VM availability used to become the permanent
// preference, forcing every subsequent launch to use a different live fit.
func TestCalibratedPoolSurvivesTransientPeak(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 40960
	for k := range m.KVPerToken {
		m.KVPerToken[k] = 144 << 10
	}
	_, initial := livePoolFit(t, m, 62880)
	req, peak := livePoolFit(t, m, 70784)
	saved := stablePool(m, req, peak, initial.PoolBytes)
	if saved.PoolTokens <= initial.PoolTokens || saved.PoolTokens > peak.PoolTokens || saved.Context != m.TrainedContext {
		t.Fatalf("invalid growth: %+v", saved)
	}
	t.Logf("shared KV tokens: initial %d, peak %d, saved %d", initial.PoolTokens, peak.PoolTokens, saved.PoolTokens)
	for _, tokens := range []int64{65760, 65728, 67328, 69792, 66688, 67744, 66880} {
		req, fit := livePoolFit(t, m, tokens)
		if got := stablePool(m, req, fit, saved.PoolBytes); got != saved {
			t.Errorf("live fit %d changed saved plan %+v to %+v", tokens, saved, got)
		}
	}
	for _, tokens := range []int64{48000, 81920} {
		req, fit := livePoolFit(t, m, tokens)
		if got := stablePool(m, req, fit, saved.PoolBytes); got != fit {
			t.Errorf("expected live fit %d under pressure or when a second context fits, got %+v", tokens, got)
		}
	}
	if got := stablePool(m, req, peak, initial.PoolBytes+1); got != peak {
		t.Fatalf("malformed pool size influenced the plan: %+v", got)
	}
	// The last page cannot be shared. Even though 81,888 tokens
	// exceed twice the trained length, two requests need 81,920.
	m.TrainedContext = 40941
	req, two := livePoolFit(t, m, 81920)
	_, short := livePoolFit(t, m, 81888)
	if got := stablePool(m, req, two, short.PoolBytes); got != two {
		t.Fatalf("missed second full context: %+v", got)
	}
}

func TestCalibratedQ8PoolAndProbe(t *testing.T) {
	t.Run("q8", func(t *testing.T) { checkCalibratedQ8Pool(t, false) })
	t.Run("q8q4", func(t *testing.T) { checkCalibratedQ8Pool(t, true) })
}

func checkCalibratedQ8Pool(t *testing.T, q4Values bool) {
	t.Helper()
	m := plannerFixture(t)
	m.TrainedContext = 40960
	perToken := m.RequestKVBytes(gpu.MetalMemoryRequest{Q8: true, Q4Values: q4Values})
	if perToken <= 0 || perToken >= m.KVBytes(false) {
		t.Fatal("fixture needs compact Q8 KV")
	}
	const tokens = 65536
	// Make the live fit one page larger than the cached preference.
	req := gpu.MetalMemoryRequest{Paged: true, Q8: true, Q4Values: q4Values, Slots: 16, Context: m.TrainedContext, PoolTokens: tokens + 32, ScratchRows: 512}
	budget, err := m.MinimumMetalBudget(req)
	if err != nil {
		t.Fatal(err)
	}
	req.Budget, req.PoolTokens, req.Context = budget, 0, 0
	live, err := m.PlanMetalMemory(req)
	if err != nil || live.PoolTokens != tokens+32 {
		t.Fatalf("live fit %+v: %v", live, err)
	}
	cached := stablePool(m, req, live, tokens*perToken)
	if cached.PoolTokens != tokens || cached.Context != m.TrainedContext {
		t.Errorf("Q8 preference ignored: %+v", cached)
	}
	plan := Plan{Capacity: 16, MaxContext: m.TrainedContext, PoolTokens: tokens, PoolBytes: tokens * perToken}
	probe, err := calibrationProbePlan(plan, m, settings{planning: plannerSettings{q8KV: true, q4Values: q4Values}}, 32*gib)
	if err != nil {
		t.Fatal(err)
	}
	if probe.PoolBytes != probe.PoolTokens*perToken || probe.PoolTokens != tokens-int64(m.TrainedContext) {
		t.Errorf("Q8 probe reserves %d bytes for %d tokens at %d bytes each", probe.PoolBytes, probe.PoolTokens, perToken)
	}
}

func TestPartialContextSurvivesMemoryFluctuations(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 262144
	for storage := range m.KVPerToken {
		m.KVPerToken[storage] = 32 << 10
	}
	_, initial := livePoolFit(t, m, 164000)
	req, peak := livePoolFit(t, m, 209408)
	saved := stablePool(m, req, peak, initial.PoolBytes)
	if saved.Context <= initial.Context || saved.Context > peak.Context {
		t.Fatalf("invalid recovered context %d", saved.Context)
	}
	for _, tokens := range []int64{209408, 209344, 207360} {
		req, fit := livePoolFit(t, m, tokens)
		if got := stablePool(m, req, fit, saved.PoolBytes); got != saved {
			t.Errorf("live fit %d changed saved plan %+v to %+v", tokens, saved, got)
		}
	}
	req, lower := livePoolFit(t, m, 160000)
	if got := stablePool(m, req, lower, saved.PoolBytes); got != lower {
		t.Fatalf("memory loss must take precedence, got %+v", got)
	}
}

func livePoolFit(t *testing.T, m gpu.ModelMemory, tokens int64) (gpu.MetalMemoryRequest, gpu.MetalMemoryCapacity) {
	t.Helper()
	req := gpu.MetalMemoryRequest{Paged: true, Slots: 16, ScratchRows: 512, PoolTokens: tokens, Context: int(min(tokens, int64(m.TrainedContext)))}
	var err error
	req.Budget, err = m.MinimumMetalBudget(req)
	if err != nil {
		t.Fatal(err)
	}
	req.PoolTokens, req.Context = 0, 0
	fit, err := m.PlanMetalMemory(req)
	if err != nil || fit.PoolTokens != tokens {
		t.Fatalf("live fit for %d tokens: %+v, %v", tokens, fit, err)
	}
	return req, fit
}

func TestCalibrationInputsRespectSpeculationMode(t *testing.T) {
	prompt := []int{7, 7, 19, 13}
	for _, mode := range []gpu.SpeculativeMode{gpu.SpeculativeAuto, gpu.SpeculativeOff, gpu.SpeculativePromptLookup, gpu.SpeculativeMTP, gpu.SpeculativeDraft} {
		for _, routed := range []bool{false, true} {
			tokens, lookup := calibrationInputs(prompt, routed, mode)
			want := []int32{7}
			if routed {
				want = []int32{7, 19, 13}
			}
			if !reflect.DeepEqual(tokens, want) {
				t.Errorf("%s routed=%t: got decode tokens %v, want %v", mode, routed, tokens, want)
			}
			var wantLookup []int
			if mode == gpu.SpeculativeAuto {
				wantLookup = prompt
			}
			if !reflect.DeepEqual(lookup, wantLookup) {
				t.Errorf("%s routed=%t: got lookup prompt %v, want %v", mode, routed, lookup, wantLookup)
			}
		}
	}
}

func TestCalibrationProbeMemoryBounds(t *testing.T) {
	m := plannerFixture(t)
	m.TrainedContext = 40960
	m.ScratchPerRow = 128 << 10
	for _, q8 := range []bool{false, true} {
		cfg := settings{planning: plannerSettings{q8KV: q8}, batchSize: 512}
		req := gpu.MetalMemoryRequest{Slots: 1, Context: 4097, Paged: true, PoolTokens: 4097, Q8: q8, ScratchRows: 64}
		budget, err := m.MinimumMetalBudget(req)
		if err != nil {
			t.Fatal(err)
		}
		plan := Plan{Capacity: 1, MaxContext: req.Context, PoolTokens: 4128, PoolBytes: 4128 * m.KVBytes(q8)}
		for _, tc := range []struct {
			extra        int64
			batch, limit int
			cache        int64
		}{
			{0, 0, 64, 0}, {-1, 0, 63, m.ScratchPerRow - 1}, {1, 0, 64, 1},
			{0, 32, 32, 32 * m.ScratchPerRow}, {0, 128, 64, 0},
			{1024 * m.ScratchPerRow, 0, 0, 63 * m.ScratchPerRow},
		} {
			cfg.microBatch = tc.batch
			probe, err := calibrationProbePlan(plan, m, cfg, budget+tc.extra)
			if err != nil {
				t.Fatal(err)
			}
			wantRows := maxCalibrationPromptRows
			if tc.limit > 0 {
				wantRows = min(wantRows, tc.limit)
			}
			if probe.PrefillChunk != wantRows {
				t.Fatalf("physical prefill limit %d, want %d", probe.PrefillChunk, wantRows)
			}
			if probe.PoolTokens != plan.PoolTokens || probe.PoolBytes != plan.PoolBytes || probe.MaxContext != plan.MaxContext || probe.TokenBudget != tc.limit || probe.WeightCacheBytes != tc.cache {
				t.Errorf("Q8=%v case %+v: probe %+v", q8, tc, probe)
			}
		}
	}
}

func TestCalibrationProbeContiguousScratch(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 8192
	req := gpu.MetalMemoryRequest{Slots: 4, Context: 4096, ScratchRows: 1}
	minimum, err := model.MinimumMetalBudget(req)
	if err != nil {
		t.Fatal(err)
	}
	plan := Plan{Capacity: 4, MaxContext: 4096}
	if _, err := calibrationProbePlan(plan, model, settings{}, minimum-1); err == nil {
		t.Fatal("probe accepted less than its fixed requirements")
	}
	probe, err := calibrationProbePlan(plan, model, settings{}, minimum+31*model.ScratchPerRow)
	if err != nil {
		t.Fatal(err)
	}
	if probe.TokenBudget != 32 || probe.PoolBytes != 0 || probe.WeightCacheBytes != 0 {
		t.Fatalf("unexpected contiguous probe %+v", probe)
	}
}
