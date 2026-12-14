package main

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type metalEngine struct {
	scheduler    *gpu.BatchScheduler
	context      int
	restoreCache func()
	stopMonitor  func()
	admission    *onlineAdmission
	startup      startupPlan
}

func (e metalEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	return e.scheduler.Submit(ctx, req)
}

func openPlannedEngine(raw *gguf.RawFileHandle, cfg settings, startup startupPlan) (metalEngine, error) {
	plan := startup.Plan
	restoreCache := configureServingWeightCache(plan.WeightCacheBytes)
	dec, err := openPlannedDecoder(raw, cfg, plan, plan.WeightCacheBytes > 0)
	if err != nil {
		restoreCache()
		return metalEngine{}, err
	}
	config := plannedSchedulerConfig(cfg, plan)
	engine := metalEngine{context: dec.Ctx(), restoreCache: restoreCache, startup: startup}
	if plan.Admission.Adaptive {
		engine.admission = newOnlineAdmission(plan.Admission, plan.Capacity, startup.Host)
		config.Admit = engine.admission.admit
		if cfg.planning.calibrate != calibrationOff {
			config.ObserveDecode = engine.admission.observe
		}
	}
	engine.scheduler, err = gpu.NewBatchScheduler(dec, config)
	if err != nil {
		dec.Close()
		restoreCache()
		return metalEngine{}, err
	}
	if engine.admission != nil {
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan struct{})
		go func() {
			defer close(done)
			engine.admission.monitor(ctx, engine.scheduler)
		}()
		engine.stopMonitor = func() { cancel(); <-done }
	}
	return engine, nil
}

func (e metalEngine) close(clean bool) {
	if e.stopMonitor != nil {
		e.stopMonitor()
	}
	e.scheduler.Close()
	e.restoreCache()
	if clean && e.admission != nil && e.startup.CachePath != "" {
		sample, err := hwprobe.Probe()
		if err != nil {
			return
		}
		e.admission.sampleHost(sample, false, time.Now())
		observed := e.admission.persistentSamples()
		if len(observed) == 0 {
			return
		}
		if err := saveServingCalibration(e.startup.CachePath, e.startup.cache, observed); err != nil {
			fmt.Fprintf(os.Stderr, "llama.go: warning: could not save serving calibration: %v\n", err)
		}
	}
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
