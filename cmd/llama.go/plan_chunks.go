package main

import (
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

func choosePrefill(cal *gpu.Calibration, user settings) int {
	if user.userSet["ubatch-size"] && user.microBatch > 0 {
		return user.tokenBudget()
	}
	limit := 2048
	if user.userSet["batch-size"] || user.explicitBatch {
		limit = max(1, user.tokenBudget())
	}
	rows := min(defaultPrefillRows, limit)
	rate := 0.0
	if cal != nil {
		for _, measurement := range cal.Prompt {
			if measurement.Prefill <= 0 || measurement.Rows < 1 || measurement.Rows > limit {
				continue
			}
			next := float64(measurement.Rows) / measurement.Prefill.Seconds()
			if next > rate || next == rate && measurement.Rows < rows {
				rows, rate = measurement.Rows, next
			}
		}
	}
	return rows
}

// A mixed prompt/decode sample does not compare standalone chunk sizes.
func incompletePrefillGrid(cal *gpu.Calibration, user settings) bool {
	if cal == nil || user.explicitBatch || user.userSet["batch-size"] || user.userSet["ubatch-size"] {
		return false
	}
	for _, timing := range cal.Prompt {
		if timing.Prefill > 0 && timing.Rows != 256 {
			return false
		}
	}
	return true
}

func choosePromptChunk(cal *gpu.Calibration, policy AdmissionPolicy, slots, tokenBudget int) int {
	limit := max(1, tokenBudget-slots)
	if cal == nil {
		return min(defaultPromptChunk, limit)
	}
	stalls := make(map[int]time.Duration)
	for _, measurement := range cal.Prompt {
		if measurement.Rows > 0 && measurement.Active > 0 && measurement.Active <= slots && measurement.Mixed > 0 {
			stalls[measurement.Rows] = max(stalls[measurement.Rows], measurement.Mixed)
		}
	}
	rows := 0
	extrapolated := limit
	for width, stall := range stalls {
		if width <= limit && stall <= policy.StallBudget {
			rows = max(rows, width)
		}
		if stall > policy.StallBudget {
			extrapolated = min(extrapolated, max(1, int(float64(width)*float64(policy.StallBudget)/float64(stall))))
		}
	}
	if rows > 0 {
		return rows
	}
	return min(defaultPromptChunk, extrapolated)
}

func chooseSpeculation(cal *gpu.Calibration, user settings) (gpu.SpeculativeMode, int) {
	explicit := user.userSet["speculative"] || user.speculative != "" && user.speculative != gpu.SpeculativeAuto
	if explicit && user.speculative != gpu.SpeculativeAuto {
		return user.speculative, 0
	}
	limit := 0
	if cal != nil {
		for _, probe := range cal.Speculation {
			if probe.Streams > 0 && probe.Proposed > 0 && probe.Ordinary > 0 && probe.Adaptive > 0 &&
				(!probe.MatchesOutput || probe.Adaptive >= probe.Ordinary) && (limit == 0 || probe.Streams < limit) {
				limit = probe.Streams
			}
		}
	}
	if limit == 1 && !explicit {
		return gpu.SpeculativeOff, 0
	}
	return gpu.SpeculativeAuto, limit
}

func chooseWeightCache(model gpu.ModelMemory, cal *gpu.Calibration, req gpu.MetalMemoryRequest, capacity gpu.MetalMemoryCapacity) int64 {
	if cal == nil || cal.WeightCache == nil {
		return 0
	}
	probe := cal.WeightCache
	if probe.Bytes <= 0 || probe.Uncached <= 0 || probe.Cached <= 0 || probe.Cached >= probe.Uncached {
		return 0
	}
	req.Context = capacity.Context
	req.WeightCacheBytes = probe.Bytes
	if req.Paged && req.PoolTokens == 0 && req.PoolBytes == 0 {
		req.PoolBytes = capacity.PoolBytes
	}
	if _, err := model.PlanMetalMemory(req); err != nil {
		return 0
	}
	return probe.Bytes
}
