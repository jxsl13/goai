package main

import (
	"io"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp/gpu"
)

func moePlannerFixture(t *testing.T) gpu.ModelMemory {
	t.Helper()
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := gpu.ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// memoryFor returns the host memory that a plan with slots experts needs.
func memoryFor(t *testing.T, m gpu.ModelMemory, cfg settings, slots int) int64 {
	t.Helper()
	low, high := int64(0), int64(64*gib)
	for high-low > 1024 {
		host := planningHost(64)
		host.HostAvailable = (low + high) / 2
		if _, err := planExpertSlots(host, m, nil, cfg, slots); err != nil {
			low = host.HostAvailable
		} else {
			high = host.HostAvailable
		}
	}
	return high
}

func TestExpertCachePlansModelThatDoesNotFit(t *testing.T) {
	m := moePlannerFixture(t)
	size, experts := m.ExpertSlotBytes()
	// Requests keep their context, so that only the experts can shrink.
	cfg := settings{parallel: 1, slotContext: 64, batchSize: 16}
	host := planningHost(64)
	plan, err := MakePlan(host, m, nil, cfg)
	if err != nil || plan.ExpertSlots != 0 {
		t.Fatalf("a model that fits plans %d expert slots: %v", plan.ExpertSlots, err)
	}

	want := experts - 1
	host.HostAvailable = memoryFor(t, m, cfg, want)
	if _, err := makePlan(host, m, nil, cfg); err == nil {
		t.Skipf("the complete fixture fits next to %d bytes per slot", size)
	}
	plan, err = MakePlan(host, m, nil, cfg)
	if err != nil || plan.ExpertSlots != want || plan.MaxContext < 64 {
		t.Fatalf("got %d slots with context %d, want %d: %v", plan.ExpertSlots, plan.MaxContext, want, err)
	}
	if !strings.Contains(strings.Join(plan.Reasons, "\n"), "are read from the GGUF") {
		t.Errorf("plan does not name the expert cache: %q", plan.Reasons)
	}
	off := cfg
	off.userSet = map[string]bool{"moe-cache-mib": true}
	if _, err := MakePlan(host, m, nil, off); err == nil {
		t.Error("--moe-cache-mib 0 still read experts on demand")
	}
}

// The cache takes what the context leaves, up to expertCacheContext tokens.
func TestExpertCacheLeavesRoomForContext(t *testing.T) {
	m := moePlannerFixture(t)
	m.TrainedContext = 4096
	_, experts := m.ExpertSlotBytes()
	cfg := settings{parallel: 1, batchSize: 16, planning: plannerSettings{fitContext: 3072}}
	host := planningHost(64)
	host.HostAvailable = memoryFor(t, m, settings{parallel: 1, slotContext: m.TrainedContext, batchSize: 16}, experts-3)
	plan, err := MakePlan(host, m, nil, cfg)
	if err != nil || plan.ExpertSlots == 0 || plan.MaxContext != m.TrainedContext {
		t.Fatalf("got %d slots with context %d, want %d tokens: %v", plan.ExpertSlots, plan.MaxContext, m.TrainedContext, err)
	}
	more, err := planExpertSlots(host, m, nil, cfg, plan.ExpertSlots+1)
	if err == nil && more.MaxContext == m.TrainedContext {
		t.Fatalf("%d slots fit as well as %d", plan.ExpertSlots+1, plan.ExpertSlots)
	}
}

func TestExpertCacheSize(t *testing.T) {
	m := moePlannerFixture(t)
	size, experts := m.ExpertSlotBytes()
	want := int(10 << 20 / size)
	if want < 8 || want >= experts {
		t.Fatalf("10 MiB hold %d of %d experts, choose another size", want, experts)
	}
	if plan, err := MakePlan(planningHost(32), m, nil, settings{expertCacheMiB: 10, slotContext: 64}); err != nil || plan.ExpertSlots != want {
		t.Fatalf("10 MiB give %d slots, want %d: %v", plan.ExpertSlots, want, err)
	}
	plan, err := MakePlan(planningHost(32), m, nil, settings{expertCacheMiB: 1 << 20, slotContext: 64})
	if err != nil || plan.ExpertSlots != experts || plan.Capacity != 1 {
		t.Fatalf("got %d of %d slots for %d streams: %v", plan.ExpertSlots, experts, plan.Capacity, err)
	}
	if _, err := MakePlan(planningHost(32), plannerFixture(t), nil, settings{expertCacheMiB: 100}); err == nil {
		t.Error("a dense model accepted --moe-cache-mib")
	}
	for _, args := range [][]string{{"--moe-cache-mib", "-1"}, {"--moe-cache-mib", "10", "-ngl", "0"}, {"--moe-cache-mib", "10", "--embedding"}} {
		if _, err := parseSettings(append([]string{"-m", "fixture"}, args...), io.Discard, noEnvironment); err == nil {
			t.Errorf("accepted %v", args)
		}
	}
	cfg, err := parseSettings([]string{"-m", "fixture"}, io.Discard, func(name string) (string, bool) {
		return "0", name == "LLAMA_ARG_MOE_CACHE_MIB"
	})
	if err != nil || !cfg.userSet["moe-cache-mib"] {
		t.Errorf("the environment does not disable the expert cache: %v", err)
	}
}

func TestExpertCacheMergeBudget(t *testing.T) {
	model := moePlannerFixture(t)
	model.TrainedContext = 8192
	cfg := settings{parallel: 1, slotContext: 8192, speculative: gpu.SpeculativeOff}
	const slots = 9
	streamed, err := model.StreamExperts(slots)
	if err != nil {
		t.Fatal(err)
	}
	budget, err := streamed.MinimumMetalBudget(planMemoryRequest(streamed, cfg, 0, 1, 512, true))
	if err != nil {
		t.Fatal(err)
	}
	extra := 2048 * streamed.MergedExpertRow
	if extra == 0 {
		t.Fatal("missing merge budget")
	}
	for _, spare := range []int64{0, extra} {
		host := planningHost(32)
		host.HostAvailable = budget + spare + gib
		plan, err := planExpertSlots(host, model, nil, cfg, slots)
		if err != nil {
			t.Fatal(err)
		}
		if plan.ExpertSlots != slots || plan.MaxContext != 8192 || plan.PrefillChunk != 512 || (plan.MergedPrefill == 2048) != (spare == extra) {
			t.Fatalf("%d spare bytes: slots=%d context=%d chunk=%d merge=%d", spare, plan.ExpertSlots, plan.MaxContext, plan.PrefillChunk, plan.MergedPrefill)
		}
	}
}
