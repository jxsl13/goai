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
	current.MetalAllocated = 14 * gib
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

func TestCalibrationProbeReservesOneServingContext(t *testing.T) {
	model := plannerFixture(t)
	perToken := model.KVBytes(false)
	plan := Plan{Capacity: 128, MaxContext: 40960, PoolTokens: 100000, PoolBytes: 100000 * perToken}
	got := calibrationProbePlan(plan, model)
	if got.Capacity != 64 || got.MaxContext != 16384 || got.PoolBytes != (plan.PoolTokens-int64(plan.MaxContext))*perToken {
		t.Fatalf("unexpected calibration pool: %+v", got)
	}
	plan.PoolTokens = int64(plan.MaxContext)
	plan.PoolBytes = plan.PoolTokens * perToken
	got = calibrationProbePlan(plan, model)
	const shortGridTokens = 16 * (512 + 32)
	if got.MaxContext != shortGridTokens || got.PoolBytes != shortGridTokens*perToken {
		t.Fatalf("narrow pool did not leave room for the short decode grid: %+v", got)
	}
	plan.PoolTokens = 4096
	plan.PoolBytes = plan.PoolTokens * perToken
	plan.MaxContext = int(plan.PoolTokens)
	got = calibrationProbePlan(plan, model)
	if got.MaxContext != plan.MaxContext || got.PoolBytes != plan.PoolBytes {
		t.Fatalf("short grid exceeded the planned serving pool: %+v", got)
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
	host.HostAvailable = host.PhysicalRAM/10 + 11*gib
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
