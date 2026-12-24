package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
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
	log          *serverLog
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
			return metalEngine{}, fmt.Errorf("gollama: Metal warmup: %w", err)
		}
	}
	config := plannedSchedulerConfig(cfg, plan)
	engine := metalEngine{log: cfg.log, context: dec.Ctx(), restoreCache: restoreCache, startup: startup}
	if plan.Admission.Adaptive {
		engine.admission = newOnlineAdmission(plan.Admission, plan.Capacity, startup.Host)
		config.Admit = engine.admission.admit
		if cfg.planning.calibrate != calibrationOff {
			config.ObserveDecode = engine.admission.observe
		}
	}
	if cfg.keepWarmSeconds > 0 {
		config.KeepWarm = keepWarm(time.Duration(cfg.keepWarmSeconds)*time.Second, hwprobe.Probe)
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
			fmt.Fprintf(atLevel(e.log, logWarning), "gollama: warning: could not save serving calibration: %v\n", err)
		}
	}
}

// loadBatchOptions prepares one set of decoder options for planning, calibration and serving.
// Calibration depends on expert placement, steered layers, active scales, adapted projections and ranks.
func (cfg *settings) loadBatchOptions(raw *gguf.RawFileHandle) error {
	directions, err := cfg.control.directions(raw.Metadata)
	if err != nil {
		return err
	}
	if cfg.cpuExpertCount == 0 && len(cfg.tensorOverrides) == 0 && mlx4Experts(raw) {
		// Metal has no MLX4 expert kernels yet.
		fmt.Fprintln(atLevel(cfg.log, logInfo), "gollama: routed experts are in MLX 4-bit format, which Metal cannot run yet; running them on the CPU as with --cpu-moe")
		cfg.cpuExpertCount = math.MaxInt
	}
	cfg.cpuExpertLayers, err = cfg.tensorOverrides.resolve(raw, cfg.cpuExpertCount)
	if err != nil {
		return err
	}
	cfg.cpuFFNLayers, err = cpuFFNLayers(raw, cfg.cpuFFNCount)
	if err != nil {
		return err
	}
	if !cfg.planning.reconstructedMLA && len(directions) == 0 && len(cfg.lora) == 0 && len(cfg.cpuExpertLayers) == 0 && len(cfg.cpuFFNLayers) == 0 && !cfg.cpuPrefill {
		return nil
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	options := make([]gpu.MetalBatchOption, 0, len(cfg.lora)+1)
	layout := sha256.New()
	if cfg.planning.reconstructedMLA {
		options = append(options, gpu.WithMetalReconstructedMLA())
		fmt.Fprintln(layout, "mla-cache=reconstructed")
	}
	if len(cfg.cpuExpertLayers) > 0 {
		options = append(options, gpu.WithMetalCPUExperts(cfg.cpuExpertLayers))
		fmt.Fprintf(layout, "cpu-experts=%v\n", cfg.cpuExpertLayers)
	}
	if len(cfg.cpuFFNLayers) > 0 {
		options = append(options, gpu.WithMetalCPUFFN(cfg.cpuFFNLayers))
		fmt.Fprintf(layout, "cpu-ffn=%v\n", cfg.cpuFFNLayers)
	}
	if cfg.cpuPrefill {
		options = append(options, gpu.WithMetalCPUPrefill())
		fmt.Fprintln(layout, "cpu-prefill")
	}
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
			return fmt.Errorf("gollama: --lora %s: %w", a.Path, err)
		}
		if adapter.Arch != "" && adapter.Arch != arch {
			return fmt.Errorf("gollama: --lora %s is for %s, the model is %s", a.Path, adapter.Arch, arch)
		}
		options = append(options, gpu.WithMetalLoRA(adapter, a.Scale))
		fmt.Fprintf(layout, "scale=%g\n", a.Scale)
		for _, name := range adapter.Names() {
			fmt.Fprintf(layout, "%q=%d\n", name, adapter.Pairs[name].Rank())
		}
	}
	cfg.batchOptions = options
	cfg.batchLayout = fmt.Sprintf("%x", layout.Sum(nil))
	return nil
}

func plannedSchedulerConfig(cfg settings, plan Plan) gpu.BatchSchedulerConfig {
	config := gpu.BatchSchedulerConfig{
		TokenBudget: plan.TokenBudget, PrefillBatch: plan.PrefillChunk, PrefillChunk: plan.PromptChunk,
		MergedPrefill: plan.MergedPrefill,
		ReusePrompt:   cfg.cachePrompt, Speculative: plan.Speculation, LookupLimit: plan.LookupLimit,
		Ngram:                     cfg.ngram,
		DisableContinuousBatching: cfg.noContinuousBatching,
	}
	config.MaxCheckpoints = cfg.ctxCheckpoints
	if cfg.userSet["ctx-checkpoints"] && cfg.ctxCheckpoints == 0 {
		config.MaxCheckpoints = -1
	}
	switch {
	case cfg.cacheRAMMiB > 0:
		config.PromptCacheBytes = int64(cfg.cacheRAMMiB) << 20
		if plan.PoolBytes > 0 {
			config.CacheIdleSlots = new(cfg.cacheIdleSlots)
		}
	case cfg.userSet["cache-ram"] && cfg.cacheRAMMiB == 0:
		config.MaxCheckpoints = -1
	}
	if cfg.userSet["checkpoint-min-step"] {
		// CLI zero allows every page. The Go zero value selects the default.
		config.CheckpointInterval = max(1, cfg.checkpointMinStep)
	}
	if plan.Admission.Adaptive {
		config.Admit = plan.Admission.permits
	}
	return config
}

func limitMLAPrefillWorkspace(dec gpudecode.BatchedLlama, bytes int64) {
	if limiter, ok := dec.(interface{ LimitMLAPrefillWorkspace(int64) }); ok {
		limiter.LimitMLAPrefillWorkspace(bytes)
	}
}

// openPlannedDecoder opens the planned Metal decoder. LoRA adapters need the
// batched decoder, which then serves each request at its own scales.
func openPlannedDecoder(raw *gguf.RawFileHandle, cfg settings, plan Plan, cache bool) (gpudecode.BatchedLlama, error) {
	dec, err := openPlannedDecoderWithOptions(raw, cfg, plan, cache)
	if err != nil {
		return nil, err
	}
	limitMLAPrefillWorkspace(dec, plan.mlaPrefillWorkspace)
	// Batched decoders select the mode before opening their disk namespace.
	// Single-slot adapters can configure it directly before their first use.
	if single, ok := dec.(interface{ SetFastCachedAttention(bool) }); ok && cfg.fastCachedAttention {
		single.SetFastCachedAttention(true)
	}
	return dec, nil
}

func openPlannedDecoderWithOptions(raw *gguf.RawFileHandle, cfg settings, plan Plan, cache bool) (gpudecode.BatchedLlama, error) {
	if plan.Capacity < 1 || plan.MaxContext < 1 {
		return nil, fmt.Errorf("gollama: invalid planned Metal capacity")
	}
	batched := cfg.planning.reconstructedMLA || plan.Capacity > 1 || plan.Speculation == gpu.SpeculativeMTP || plan.PoolBytes > 0 || plan.ExpertSlots > 0 || cache || len(cfg.lora) != 0 || len(cfg.control.files) != 0
	switch {
	case batched && cfg.planning.q8KV && plan.PoolBytes == 0:
		return nil, fmt.Errorf("gollama: Q8 Metal KV serves several sequences only from the shared KV pool")
	case batched || (len(cfg.cpuExpertLayers) > 0 || len(cfg.cpuFFNLayers) > 0 || cfg.cpuPrefill) && !cfg.planning.q8KV:
		options := []gpu.MetalBatchOption{
			gpu.WithMetalKVPoolBytes(plan.PoolBytes), gpu.WithMetalBatchWeightCache(cache),
			gpu.WithMetalSlotPromptSimilarity(float32(cfg.slotSimilarity)),
		}
		if cfg.fastCachedAttention {
			options = append(options, gpu.WithMetalFastCachedAttentionRows(plan.PrefillChunk))
		}
		if plan.HeadScreen {
			options = append(options, gpu.WithMetalHeadScreen())
		}
		if cfg.planning.q4Values {
			options = append(options, gpu.WithMetalKVQ8Q4())
		} else if cfg.planning.q8KV {
			options = append(options, gpu.WithMetalKVQ8())
		}
		if cfg.userSet["cache-ram"] && cfg.cacheRAMMiB == 0 {
			options = append(options, gpu.WithMetalSlotOnlyCache())
		}
		if plan.ExpertSlots > 0 {
			options = append(options, gpu.WithMetalExpertStream(plan.ExpertSlots))
		}
		options = append(options, cfg.batchOptions...)
		if cfg.cacheDisk != "" {
			if plan.PoolBytes == 0 {
				return nil, fmt.Errorf("gollama: --cache-disk needs the paged Metal KV pool, which this model or KV type does not use")
			}
			options = append(options, gpu.WithMetalKVDiskCache(cfg.cacheDisk, int64(cfg.cacheDiskMaxMiB)<<20, cfg.cacheDiskMinTokens))
		}
		dec, err := gpu.NewBatchedMetalFromGGUF(raw, plan.Capacity, plan.MaxContext, options...)
		if err != nil && cfg.cacheDisk != "" {
			err = fmt.Errorf("gollama: --cache-disk: %w", err)
		}
		return dec, err
	case cfg.cacheDisk != "":
		return nil, fmt.Errorf("gollama: --cache-disk needs the paged Metal KV pool, which this model or KV type does not use")
	case cfg.planning.q8KV:
		return gpu.NewSingleMetalBatchDecoder(raw, plan.MaxContext, gpu.WithQwen35Q8KV(), gpu.WithQwen35CPUExperts(cfg.cpuExpertLayers))
	default:
		return gpu.NewSingleMetalBatchDecoder(raw, plan.MaxContext)
	}
}

// mlx4Experts reports whether the routed expert banks of raw are MLX4, as
// in a converted MLX checkpoint.
func mlx4Experts(raw *gguf.RawFileHandle) bool {
	for name, t := range raw.Tensors {
		if strings.HasSuffix(name, "_exps.weight") && t.GGType == uint32(gguf.MLX4) {
			return true
		}
	}
	return false
}
