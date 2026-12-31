package gpu

import (
	"math"
	"testing"
)

func TestMinimumMetalBudget(t *testing.T) {
	model := ModelMemory{TrainedContext: 40960, Batchable: true, SupportsQ8KV: true, SupportsPagedQ8KV: true,
		Weights: 1 << 30, MetalWeights: 2 << 30, FixedScratch: 129 << 20, ScratchPerRow: 12345, logitRowBytes: 4096,
		StatePerStream: 5 << 20, singleHistory: 113, KVPerToken: map[kvStorage]int64{kvF16: 1024, kvQ8: 544, kvQ8Q4: 432},
		Draft: &DraftMemory{StatePerStream: 8192, FixedScratch: 16384, ScratchPerRow: 1024, KVPerToken: map[kvStorage]int64{kvF16: 128, kvQ8: 68}},
	}
	check := func(m ModelMemory, req MetalMemoryRequest) {
		t.Helper()
		budget, err := m.MinimumMetalBudget(req)
		if err != nil {
			t.Fatalf("%+v: %v", req, err)
		}
		req.Budget = budget
		plan, err := m.PlanMetalMemory(req)
		if err != nil || plan.Context < max(1, req.Context) {
			t.Fatalf("exact budget %+v: %+v, %v", req, plan, err)
		}
		req.Budget--
		if _, err := m.PlanMetalMemory(req); err == nil {
			t.Fatalf("one byte short accepted: %+v", req)
		}
	}
	for _, slots := range []int{1, 3, 64, 512} {
		for _, ctx := range []int{0, 1, 31, 32, 33, 1025, 40960} {
			for _, q8 := range []bool{false, true} {
				req := MetalMemoryRequest{Slots: slots, Context: ctx, ScratchRows: 256, WeightCacheBytes: 1234, Q8: q8}
				check(model, req)
				local := model
				local.windowKV = []windowKVMemory{{maxTokens: 32, bytesPerToken: 2048}, {maxTokens: 1024, bytesPerToken: 4096}}
				check(local, req)
				req.UseDraft = true
				check(model, req)
				req.UseDraft = false
				req.Paged = true
				check(model, req)
				req.PoolTokens = int64(ctx) + 37
				check(model, req)
				req.PoolTokens = 0
				req.PoolBytes = int64(ctx+64)*model.KVBytes(q8) + 11
				check(model, req)
				if req.Q4Values = true; q8 {
					check(model, req)
					req.PoolBytes, req.PoolTokens = 0, int64(ctx)+37
					check(model, req)
				} else if _, err := model.MinimumMetalBudget(req); err == nil {
					t.Fatal("accepted four-bit values with binary16 keys")
				}
				req.Q8, req.Paged, req.PoolBytes, req.PoolTokens = true, false, 0, 0
				if _, err := model.MinimumMetalBudget(req); err == nil {
					t.Fatal("accepted four-bit values without a shared pool")
				}
			}
		}
	}
	if model.KVBytes(false) != 1024 || model.KVBytes(true) != 544 {
		t.Fatal("draft changed target KV profile")
	}
}

func TestMinimumMetalBudgetRejectsOverflow(t *testing.T) {
	m := ModelMemory{TrainedContext: 4096, Batchable: true, KVPerToken: map[kvStorage]int64{kvF16: 1024}, ScratchPerRow: 4096}
	for _, req := range []MetalMemoryRequest{
		{Slots: 1, WeightCacheBytes: math.MaxInt64},
		{Slots: 1, Paged: true, PoolBytes: math.MaxInt64},
		{Slots: 1, Paged: true, PoolBytes: 32 * 1024, Context: 33},
		{Slots: 1, Paged: true, PoolTokens: 31, Context: 32},
		{Slots: 1, WeightCacheBytes: math.MaxInt64 - decoderMemoryReserve - 1023, Context: 1},
		{Slots: 1, Paged: true, WeightCacheBytes: math.MaxInt64 - decoderMemoryReserve - 32*1024 - 3, Context: 1},
	} {
		if _, err := m.MinimumMetalBudget(req); err == nil {
			t.Fatalf("accepted impossible request: %+v", req)
		}
	}
}

func TestMetalContiguousLimitAcrossSlots(t *testing.T) {
	m := ModelMemory{TrainedContext: 4096, Batchable: true, contiguousLimit: 1024, KVPerToken: map[kvStorage]int64{kvF16: 128 << 10}}
	req := MetalMemoryRequest{Slots: 4, Budget: 8 << 30}
	fit, err := m.PlanMetalMemory(req)
	if err != nil || fit.Context != 256 {
		t.Fatalf("automatic context %+v, error %v", fit, err)
	}
	req.Context = 257
	if _, err := m.MinimumMetalBudget(req); err == nil {
		t.Fatal("accepted oversized contiguous KV allocation")
	}
	req.Paged = true
	if _, err := m.PlanMetalMemory(req); err != nil {
		t.Fatal(err)
	}
}
