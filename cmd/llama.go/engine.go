package main

import (
	"context"
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type metalEngine struct {
	scheduler    *gpu.BatchScheduler
	context      int
	restoreCache func()
}

func (e metalEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	return e.scheduler.Submit(ctx, req)
}

func openPlannedEngine(raw *gguf.RawFileHandle, cfg settings, plan Plan) (metalEngine, error) {
	restoreCache := configureServingWeightCache(plan.WeightCacheBytes)
	dec, err := openPlannedDecoder(raw, cfg, plan, plan.WeightCacheBytes > 0)
	if err != nil {
		restoreCache()
		return metalEngine{}, err
	}
	scheduler, err := gpu.NewBatchScheduler(dec, plannedSchedulerConfig(cfg, plan))
	if err != nil {
		dec.Close()
		restoreCache()
		return metalEngine{}, err
	}
	return metalEngine{scheduler: scheduler, context: dec.Ctx(), restoreCache: restoreCache}, nil
}

func (e metalEngine) close() {
	e.scheduler.Close()
	e.restoreCache()
}

func plannedSchedulerConfig(cfg settings, plan Plan) gpu.BatchSchedulerConfig {
	config := gpu.BatchSchedulerConfig{
		TokenBudget: plan.TokenBudget, PrefillBatch: plan.PrefillChunk, PrefillChunk: plan.PromptChunk,
		ReusePrompt: cfg.cachePrompt, Speculative: plan.Speculation, LookupLimit: plan.LookupLimit,
	}
	if plan.Admission.Adaptive {
		config.Admit = func(state gpu.AdmissionState) bool {
			return plan.Admission.permits(state.Running, state.KVTokens, state.CandidatePrompt)
		}
	}
	return config
}

func openPlannedDecoder(raw *gguf.RawFileHandle, cfg settings, plan Plan, cache bool) (gpudecode.BatchedLlama, error) {
	if plan.Capacity < 1 || plan.MaxContext < 1 {
		return nil, fmt.Errorf("llama.go: invalid planned Metal capacity")
	}
	batched := plan.Capacity > 1 || plan.Speculation == gpu.SpeculativeMTP || plan.PoolBytes > 0 || cache
	switch {
	case batched && cfg.planning.q8KV:
		return nil, fmt.Errorf("llama.go: Q8 Metal KV requires one contiguous sequence slot")
	case batched:
		return gpu.NewBatchedMetalFromGGUF(raw, plan.Capacity, plan.MaxContext,
			gpu.WithMetalKVPoolBytes(plan.PoolBytes), gpu.WithMetalBatchWeightCache(cache))
	case cfg.planning.q8KV:
		return gpu.NewSingleMetalBatchDecoder(raw, plan.MaxContext, gpu.WithQwen35Q8KV())
	default:
		return gpu.NewSingleMetalBatchDecoder(raw, plan.MaxContext)
	}
}
