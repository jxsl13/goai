package main

import (
	"fmt"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

func choosePrefill(cal *gpu.Calibration, user settings) int {
	if user.microBatch > 0 {
		return user.explicitTokenBudget()
	}
	limit := 2048
	if user.userSet["batch-size"] {
		limit = max(1, user.batchSize)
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

// mergedPrefillRows returns the widest pass with merged experts, or zero
// if the model or the settings rule it out. An explicit batch size limits
// every pass.
func mergedPrefillRows(model gpu.ModelMemory, user settings, plan Plan, paged bool) int {
	if model.MergedExpertRow == 0 || model.HostExpertBytes > 0 || !paged || user.explicitTokenBudget() > 0 ||
		len(user.lora) > 0 || plan.Speculation == gpu.SpeculativeDraft {
		return 0
	}
	return 2048
}

// A mixed prompt/decode sample does not compare standalone chunk sizes.
func incompletePrefillGrid(cal *gpu.Calibration, user settings) bool {
	if cal == nil || user.explicitTokenBudget() > 0 {
		return false
	}
	for _, timing := range cal.Prompt {
		if timing.Prefill > 0 && timing.Rows != 256 {
			return false
		}
	}
	return true
}

func mixedPromptLimit(tokenBudget, scratchRows, slots int) int {
	// The scheduler subtracts ready decode rows from the token budget
	// each step. Only a smaller scratch allocation needs a static reserve.
	if scratchRows < tokenBudget {
		return max(1, scratchRows-slots)
	}
	return max(1, tokenBudget-1)
}

// With calibration disabled, budget one weight read per eight-row
// tile and leave half the stall budget for attention and scheduling.
// Fourteen tiles are the last paired width before the 128-row GEMM path.
func densePromptFallback(policy AdmissionPolicy, slots, context, limit int) (int, string) {
	const tiles = 14
	const rows = tiles * 8
	active := slots - 1
	step := policy.stepTime(active, active*min(admissionProbeContext, context))
	if limit < rows || context < rows || step <= 0 || step > policy.StallBudget/(2*tiles) {
		return choosePromptChunk(nil, policy, slots, limit)
	}
	return rows, fmt.Sprintf("using up to %d mixed prompt rows on M2 Pro from a %s bandwidth estimate per tile", rows, step.Round(time.Microsecond))
}

func choosePromptChunk(cal *gpu.Calibration, policy AdmissionPolicy, slots, limit int) (int, string) {
	fallback := min(defaultPromptChunk, limit)
	stalls := make(map[int]time.Duration)
	if cal != nil {
		for _, m := range cal.Prompt {
			if m.Rows > 0 && m.Active > 0 && m.Active <= slots && m.Mixed > 0 {
				stalls[m.Rows] = max(stalls[m.Rows], m.Mixed)
			}
		}
	}
	rows, estimate, basis := 0, fallback, 0
	for width, stall := range stalls {
		if stall <= policy.StallBudget {
			if width <= limit {
				rows = max(rows, width)
			}
			continue
		}
		scaled := max(1, int(float64(width)*float64(policy.StallBudget)/float64(stall)))
		if scaled < estimate || scaled == estimate && width < basis {
			estimate, basis = scaled, width
		}
	}
	if rows > 0 {
		return rows, fmt.Sprintf("%d mixed prompt rows took %s within the %s stall budget", rows, stalls[rows].Round(time.Millisecond), policy.StallBudget.Round(time.Millisecond))
	}
	if basis > 0 {
		return estimate, fmt.Sprintf("estimated %d mixed prompt rows because %d took %s against a %s stall budget", estimate, basis, stalls[basis].Round(time.Millisecond), policy.StallBudget.Round(time.Millisecond))
	}
	return fallback, fmt.Sprintf("using the default mixed prompt limit capped at %d rows by the token budget", fallback)
}

func chooseSpeculation(cal *gpu.Calibration, user settings) (gpu.SpeculativeMode, int) {
	explicit := user.userSet["speculative"] || user.speculative != "" && user.speculative != gpu.SpeculativeAuto
	if explicit && user.speculative != gpu.SpeculativeAuto {
		return user.speculative, 0
	}
	limit, widest := 0, 0
	if cal != nil {
		for _, probe := range cal.Speculation {
			if probe.Streams < 1 || probe.Proposed < 1 || probe.Ordinary <= 0 || probe.Adaptive <= 0 {
				continue
			}
			if probe.MatchesOutput && probe.Adaptive < probe.Ordinary {
				widest = max(widest, probe.Streams)
			} else if limit == 0 || probe.Streams < limit {
				limit = probe.Streams
			}
		}
	}
	// The scheduler pauses at 16 by default. Keep a faster verified
	// width enabled, without extending the result beyond the last probe.
	if limit == 0 && widest >= 16 {
		limit = widest + 1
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
