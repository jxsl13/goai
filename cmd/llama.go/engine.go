package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp"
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
	// Warm the serving decoder before the scheduler owns it. A disposable
	// sequence keeps warmup out of prompt reuse, metrics and admission samples.
	if cfg.warmup {
		if err := warmMetalDecoder(dec, int32(warmupToken(raw.Metadata))); err != nil {
			dec.Close()
			restoreCache()
			return metalEngine{}, fmt.Errorf("llama.go: Metal warmup: %w", err)
		}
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
	if plan.Speculation == gpu.SpeculativeDraft {
		if config.Draft, err = openDraftModel(cfg, plan); err != nil {
			dec.Close()
			restoreCache()
			return metalEngine{}, err
		}
	}
	engine.scheduler, err = gpu.NewBatchScheduler(dec, config)
	if err != nil {
		dec.Close()
		if config.Draft != nil {
			config.Draft.Decoder.Close()
		}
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

func warmMetalDecoder(dec gpudecode.BatchedLlama, token int32) error {
	seq := dec.NewSequence()
	if seq == nil {
		return fmt.Errorf("no free sequence")
	}
	defer seq.Release()
	_, err := dec.Decode([]gpudecode.BatchSequence{seq}, []int32{token})
	return err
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

// loadAdapters prepares one set of adapter options for planning, calibration and serving.
// Calibration depends on the steered layers, active scales, adapted projections and ranks.
func (cfg *settings) loadAdapters(raw *gguf.RawFileHandle) error {
	directions, err := cfg.control.directions(raw.Metadata)
	if err != nil {
		return err
	}
	if len(directions) == 0 && len(cfg.lora) == 0 && cfg.cpuMoE == 0 {
		return nil
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	options := make([]gpu.MetalBatchOption, 0, len(cfg.lora)+1)
	layout := sha256.New()
	for layer, dir := range directions {
		if dir != nil {
			fmt.Fprintf(layout, "control=%d width=%d\n", layer, len(dir))
		}
	}
	if len(directions) > 0 {
		options = append(options, gpu.WithMetalControlVector(directions))
	}
	for _, a := range cfg.lora {
		adapter, err := nlp.ReadLoRAGGUF(a.Path)
		if err != nil {
			return fmt.Errorf("llama.go: --lora %s: %w", a.Path, err)
		}
		if adapter.Arch != "" && adapter.Arch != arch {
			return fmt.Errorf("llama.go: --lora %s is for %s, the model is %s", a.Path, adapter.Arch, arch)
		}
		options = append(options, gpu.WithMetalLoRA(adapter, a.Scale))
		fmt.Fprintf(layout, "scale=%g\n", a.Scale)
		for _, name := range adapter.Names() {
			fmt.Fprintf(layout, "%q=%d\n", name, adapter.Pairs[name].Rank())
		}
	}
	if cfg.cpuMoE > 0 {
		if hasExpertWeights(raw) {
			options = append(options, gpu.WithMetalHostExperts(cfg.cpuMoE))
			fmt.Fprintf(layout, "cpu-moe=%d\n", cfg.cpuMoE)
		} else {
			fmt.Fprintln(os.Stderr, "llama.go: --cpu-moe and --n-cpu-moe have no effect: the model has no expert weights")
		}
	}
	cfg.adapterOptions = options
	cfg.adapterLayout = fmt.Sprintf("%x", layout.Sum(nil))
	return nil
}

func plannedSchedulerConfig(cfg settings, plan Plan) gpu.BatchSchedulerConfig {
	config := gpu.BatchSchedulerConfig{
		TokenBudget: plan.TokenBudget, PrefillBatch: plan.PrefillChunk, PrefillChunk: plan.PromptChunk,
		ReusePrompt: cfg.cachePrompt, Speculative: plan.Speculation, LookupLimit: plan.LookupLimit,
	}
	if plan.Admission.Adaptive {
		config.Admit = plan.Admission.permits
	}
	return config
}

// openPlannedDecoder opens the planned Metal decoder. LoRA adapters need the
// batched decoder, which then serves each request at its own scales.
func openPlannedDecoder(raw *gguf.RawFileHandle, cfg settings, plan Plan, cache bool) (gpudecode.BatchedLlama, error) {
	if plan.Capacity < 1 || plan.MaxContext < 1 {
		return nil, fmt.Errorf("llama.go: invalid planned Metal capacity")
	}
	batched := plan.Capacity > 1 || plan.Speculation == gpu.SpeculativeMTP || plan.PoolBytes > 0 || cache || len(cfg.adapterOptions) != 0
	switch {
	case batched && cfg.planning.q8KV:
		return nil, fmt.Errorf("llama.go: Q8 Metal KV requires one contiguous sequence slot")
	case batched:
		options := []gpu.MetalBatchOption{gpu.WithMetalKVPoolBytes(plan.PoolBytes), gpu.WithMetalBatchWeightCache(cache)}
		options = append(options, cfg.adapterOptions...)
		return gpu.NewBatchedMetalFromGGUF(raw, plan.Capacity, plan.MaxContext, options...)
	case cfg.planning.q8KV:
		return gpu.NewSingleMetalBatchDecoder(raw, plan.MaxContext, gpu.WithQwen35Q8KV())
	default:
		return gpu.NewSingleMetalBatchDecoder(raw, plan.MaxContext)
	}
}

// hasExpertWeights reports whether the model stores routed expert banks.
func hasExpertWeights(raw *gguf.RawFileHandle) bool {
	for name := range raw.Tensors {
		if strings.HasSuffix(name, "_exps.weight") {
			return true
		}
	}
	return false
}
