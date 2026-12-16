package main

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

func TestVisionPlanFitsBothDecoders(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 262144
	model.Weights = gib
	model.ScratchPerRow = 128 << 10
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 32 << 10
	}
	path := filepath.Join(t.TempDir(), "projector.gguf")
	if err := os.WriteFile(path, make([]byte, 4096), 0600); err != nil {
		t.Fatal(err)
	}
	v, err := profileVision(path, model)
	if err != nil {
		t.Fatal(err)
	}
	host := planningHost(8)
	budget := host.MetalBudget - gib
	for _, paged := range []bool{false, true} {
		cfg := settings{parallel: 1, unifiedKV: paged, userSet: map[string]bool{"kv-unified": true, "ubatch-size": true}, microBatch: 512, batchSize: 512}
		text, err := MakePlan(host, model, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		cfg.planning.vision = v
		p, err := MakePlan(host, model, nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if p.MaxContext >= text.MaxContext || p.MaxContext < 4096 || !strings.Contains(strings.Join(p.Reasons, " "), "--mmproj") {
			t.Fatalf("paged=%v text context=%d combined=%+v", paged, text.MaxContext, p)
		}
		// Independently price both decoder layouts at the boundary, including
		// the page table and the image decoder's separate prefill workspace.
		for _, n := range []int{p.MaxContext, p.MaxContext + 1} {
			req := planMemoryRequest(model, cfg, budget, 1, p.PrefillChunk, paged)
			req.Context = n
			textBytes, err := minimumMetalBudget(model, req)
			if err != nil {
				t.Fatal(err)
			}
			imageBytes, err := minimumMetalBudget(model, gpu.MetalMemoryRequest{Slots: 1, Context: n, ScratchRows: imagePrefillRows})
			if err != nil {
				t.Fatal(err)
			}
			if fits := textBytes+imageBytes+4096 <= budget; fits != (n == p.MaxContext) {
				t.Fatalf("paged=%v context=%d need %d bytes, have %d", paged, n, textBytes+imageBytes+4096, budget)
			}
		}
		cfg.slotContext = p.MaxContext + 1
		if _, err := MakePlan(host, model, nil, cfg); err == nil || !strings.Contains(err.Error(), "--mmproj") {
			t.Fatalf("explicit overcommit: %v", err)
		}
		cfg.slotContext = 4096
		if fixed, err := MakePlan(host, model, nil, cfg); err != nil || fixed.MaxContext != 4096 {
			t.Fatalf("explicit context=%d err=%v", fixed.MaxContext, err)
		}
	}
}

func TestVisionPlanRechecksCachedPool(t *testing.T) {
	model := plannerFixture(t)
	model.TrainedContext = 262144
	for storage := range model.KVPerToken {
		model.KVPerToken[storage] = 32 << 10
	}
	cfg := settings{parallel: 2, batchSize: 512}
	cfg.planning.vision = visionMemory{fixed: gib, kv: 32 << 10, scratch: 128 << 10}
	initial, err := MakePlan(planningHost(32), model, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.planning.calibratedPool = initial.PoolBytes
	small, err := MakePlan(planningHost(8), model, &gpu.Calibration{}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if small.PoolBytes >= initial.PoolBytes || small.MaxContext >= initial.MaxContext {
		t.Fatalf("stale capacity: %+v", small)
	}
}

func TestVisionReservationBounds(t *testing.T) {
	v := visionMemory{fixed: 1, kv: math.MaxInt64, scratch: 1}
	if _, ok := v.reserve(math.MaxInt64, 2); ok {
		t.Fatal("KV overflow accepted")
	}
	v.kv, v.scratch = 1, math.MaxInt64
	if _, ok := v.reserve(math.MaxInt64, 3); ok {
		t.Fatal("scratch overflow accepted")
	}
	if left, ok := v.reserve(2, 1); !ok || left != 0 {
		t.Fatal("single token should not need extra prefill scratch")
	}
}

func TestVisionAndDraftReservations(t *testing.T) {
	target := plannerFixture(t)
	target.TrainedContext = 65536
	target.Weights = gib
	draft := target
	draft.StatePerStream = 0
	cfg := settings{parallel: 1, slotContext: 8192, speculative: gpu.SpeculativeDraft}
	cfg.planning.draft = &draft
	cfg.planning.vision = visionMemory{fixed: gib, kv: 12 << 10, scratch: 128 << 10}
	p, err := MakePlan(planningHost(8), target, nil, cfg)
	if err != nil || p.DraftContext != 8192 || p.MaxContext != 8192 {
		t.Fatalf("combined plan %+v: %v", p, err)
	}
	cfg.planning.vision.fixed = 4 * gib
	if _, _, err := reserveDraft(target, draft, cfg, 5*gib, 512, true); err == nil {
		t.Fatal("draft ignored the image reservation")
	}
}
