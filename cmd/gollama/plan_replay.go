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

// Match only the generation blocks. GGUF includes trailing draft
// blocks in block_count even when the server runs without a draft.
func denseReplayLayout(raw *gguf.RawFileHandle) bool {
	if raw.Metadata["general.architecture"] != "qwen35" {
		return false
	}
	layers, ok := metadataInt(raw.Metadata["qwen35.block_count"])
	if !ok {
		return false
	}
	if v := raw.Metadata["qwen35.nextn_predict_layers"]; v != nil {
		draft, valid := metadataInt(v)
		if !valid || draft >= layers {
			return false
		}
		layers -= draft
	}
	width, _ := metadataInt(raw.Metadata["qwen35.embedding_length"])
	gate := raw.Tensors["blk.0.ffn_gate.weight"].GGType
	switch gguf.QuantType(gate) {
	case gguf.MLX4, gguf.IQ4_XS:
		if layers != 32 || width != 4096 {
			return false
		}
	case gguf.Q4_K:
		if !(layers == 32 && (width == 4096 || width == 2560) || layers == 24 && width == 1024) {
			return false
		}
	default:
		return false
	}
	for i := range layers {
		if raw.Tensors[fmt.Sprintf("blk.%d.ffn_gate.weight", i)].GGType != gate {
			return false
		}
	}
	return true
}

// Fit prompt replays, including the ordinary 256 MiB pool.
// Refit the unchanged request so explicit limits, slot count and
// scratch width must still fit. The caller compares automatic capacities
// after applying the cached pool preference to both plans.
func reservePromptReplays(model gpu.ModelMemory, cfg settings, req gpu.MetalMemoryRequest) (gpu.MetalMemoryRequest, gpu.MetalMemoryCapacity, int64) {
	const base = 256 << 20
	limit := int64(2 * base)
	if cfg.planning.denseReplays && shareReplayKV(req) {
		// Sixteen 50.25 MiB states fit below 1 GiB. Only the base is reserved.
		limit = 4 * base
	}
	if req.Slots < 2 || model.StatePerStream <= 0 || model.StatePerStream > limit/int64(req.Slots) ||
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
		// A long prompt may need its last full page and its final state.
		// Both must fit the configured cache and the second is reclaimable.
		if cfg.planning.denseReplays && cfg.ctxCheckpoints != 1 && total <= req.Budget/2 &&
			(cfg.cacheRAMMiB < 0 || int64(cfg.cacheRAMMiB)<<20 >= 2*total) {
			total *= 2
		}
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
