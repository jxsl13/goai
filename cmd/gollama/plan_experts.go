package main

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

// errPlanMemory marks a model that does not fit into memory.
var errPlanMemory = errors.New("Metal plan")

const (
	routedEstimate = "bandwidth estimate uses selected experts while fit reserves all weights"
	// expertCacheContext is the context that an automatic expert cache leaves
	// room for. Every token that needs a read costs more than a longer
	// context is worth.
	expertCacheContext = 32 << 10
	// An automatic expert cache must hold this share of the experts.
	minExpertShare = 4
)

// planExpertCache plans for the cache size that the user chose.
func planExpertCache(host hwprobe.Host, model gpu.ModelMemory, cal *gpu.Calibration, user settings) (Plan, error) {
	size, experts := model.ExpertSlotBytes()
	if size == 0 {
		return Plan{}, fmt.Errorf("gollama: --moe-cache-mib requires a Qwen3.5 MoE model")
	}
	return planExpertSlots(host, model, cal, user, int(min(int64(user.expertCacheMiB)<<20/size, int64(experts))))
}

func planExpertSlots(host hwprobe.Host, model gpu.ModelMemory, cal *gpu.Calibration, user settings, slots int) (Plan, error) {
	size, experts := model.ExpertSlotBytes()
	model, err := model.StreamExperts(slots)
	if err != nil {
		return Plan{}, err
	}
	if user.parallel < 1 {
		// Requests that run together select more experts, so that each of
		// them would wait for the reads of all.
		user.parallel = 1
	}
	plan, err := makePlan(host, model, cal, user)
	if err != nil {
		return Plan{}, err
	}
	if plan.PoolBytes == 0 && plan.Speculation != gpu.SpeculativeMTP {
		return Plan{}, fmt.Errorf("gollama: reading experts on demand requires shared KV")
	}
	plan.ExpertSlots = slots
	plan.Reasons = slices.DeleteFunc(plan.Reasons, func(reason string) bool { return reason == routedEstimate })
	plan.Reasons = append(plan.Reasons, fmt.Sprintf("%d of %d experts per layer stay in memory (%.2f GiB), the others are read from the GGUF",
		slots, experts, float64(int64(slots)*size)/float64(gib)))
	return plan, nil
}

// fitExpertCache looks for the largest expert cache with which a model that
// is too large fits. It keeps the requested context.
func fitExpertCache(host hwprobe.Host, model gpu.ModelMemory, cal *gpu.Calibration, user settings) (Plan, bool) {
	size, experts := model.ExpertSlotBytes()
	if size == 0 || model.HostExpertBytes > 0 || user.userSet["moe-cache-mib"] {
		return Plan{}, false
	}
	context := min(expertCacheContext, model.TrainedContext)
	if user.slotContext > 0 || user.totalContext > 0 || user.kvPoolBytes > 0 {
		context = 0
	}
	// The first size can be too small for the context, but it must fit.
	low, high := experts/minExpertShare, experts
	for low < experts {
		if _, err := model.StreamExperts(low); err == nil {
			break
		}
		low++ // the experts of one token need more slots
	}
	best, err := planExpertSlots(host, model, cal, user, low)
	if err != nil {
		return Plan{}, false
	}
	for high-low > 1 {
		slots := (low + high) / 2
		plan, err := planExpertSlots(host, model, cal, user, slots)
		if err != nil || plan.MaxContext < context {
			high = slots
			continue
		}
		low, best = slots, plan
	}
	return best, true
}
