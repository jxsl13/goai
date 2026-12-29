package main

import (
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
)

// Match the resident grouped expert layout before trading any context
// for replay storage. Checking the first gate alone misses mixed banks.
func groupedReplayLayout(raw *gguf.RawFileHandle) bool {
	for field, want := range map[string]int{
		"block_count": 40, "embedding_length": 2048, "expert_feed_forward_length": 512,
		"expert_used_count": 8, "expert_count": 256,
	} {
		if n, ok := metadataInt(raw.Metadata["qwen35moe."+field]); !ok || n != want {
			return false
		}
	}
	for i := range 40 {
		for _, proj := range []string{"gate", "up", "down"} {
			if raw.Tensors[fmt.Sprintf("blk.%d.ffn_%s_exps.weight", i, proj)].GGType != uint32(gguf.MLX4) {
				return false
			}
		}
	}
	return true
}

// Reserve one replay per stream, including the ordinary 256 MiB pool.
// Refit the unchanged request so explicit limits, slot count and
// scratch width must still fit. The caller compares automatic capacities
// after applying the cached pool preference to both plans.
func reservePromptReplays(model gpu.ModelMemory, cfg settings, req gpu.MetalMemoryRequest) (gpu.MetalMemoryRequest, gpu.MetalMemoryCapacity, int64) {
	const base = 256 << 20
	if req.Slots < 2 || model.StatePerStream <= 0 || model.StatePerStream > 2*base/int64(req.Slots) ||
		cfg.userSet["ctx-checkpoints"] && cfg.ctxCheckpoints == 0 {
		return req, gpu.MetalMemoryCapacity{}, 0
	}
	total := model.StatePerStream * int64(req.Slots)
	if total <= base || total > req.Budget || cfg.cacheRAMMiB >= 0 && int64(cfg.cacheRAMMiB)<<20 < total {
		return req, gpu.MetalMemoryCapacity{}, 0
	}
	trial := req
	// A dynamically sized KV pool can lend uncommitted storage to
	// optional replays. Explicit capacities retain a separate reservation.
	if shareReplayKV(req) {
		trial.Budget -= base
	} else {
		trial.Budget -= total
	}
	fit, err := model.PlanMetalMemory(trial)
	if err != nil {
		return req, gpu.MetalMemoryCapacity{}, 0
	}
	return trial, fit, total
}

func shareReplayKV(req gpu.MetalMemoryRequest) bool {
	return req.Paged && req.Context == 0 && req.PoolTokens == 0 && req.PoolBytes == 0
}
