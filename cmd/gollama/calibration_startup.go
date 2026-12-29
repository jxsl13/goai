package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type startupPlan struct {
	Plan        Plan
	Host        hwprobe.Host
	Model       gpu.ModelMemory
	Profile     string
	Source      string
	Measurement time.Duration
	CachePath   string
	cache       calibrationRecord
	KVType      string
}

func makeStartupPlan(ctx context.Context, raw *gguf.RawFileHandle, path string, cfg settings, tokenizer serve.Tokenizer, log io.Writer) (startupPlan, error) {
	host, err := hwprobe.Probe()
	if err != nil {
		return startupPlan{}, fmt.Errorf("gollama: inspect Metal host: %w", err)
	}
	model, err := gpu.ProfileGGUF(raw, cfg.batchOptions...)
	if err != nil {
		return startupPlan{}, err
	}
	if cfg.mmproj != "" {
		cfg.planning.vision, err = profileVision(cfg.mmproj, model)
		if err != nil {
			return startupPlan{}, err
		}
		arch, _ := raw.Metadata["general.architecture"].(string)
		cfg.planning.vision.batches = sharesMediaDecoder(arch, true)
		if visionArchitecture(arch) {
			cfg.planning.vision, err = cfg.planning.vision.withImageCache(model.StatePerStream)
			if err != nil {
				return startupPlan{}, err
			}
		}
	}
	if cfg.draftRaw != nil {
		profile, err := gpu.ProfileGGUF(cfg.draftRaw)
		if err != nil {
			return startupPlan{}, fmt.Errorf("gollama: profile draft model: %w", err)
		}
		cfg.planning.draft = &profile
	}
	gate := raw.Tensors["blk.0.ffn_gate.weight"]
	cfg.planning.denseTiles = host.GPUName == "Apple M2 Pro" && raw.Metadata["general.architecture"] == "llama" &&
		gate.GGType == uint32(gguf.Q4_K) && len(gate.Shape) == 2 && gate.Shape[0] >= 4096 && gate.Shape[1] >= 2048 &&
		len(cfg.lora) == 0 && !model.RoutedDecode() && model.StatePerStream == 0
	cfg.planning.mlx4Experts = raw.Metadata["general.architecture"] == "qwen35moe" &&
		raw.Tensors["blk.0.ffn_gate_exps.weight"].GGType == uint32(gguf.MLX4)
	cfg.planning.replayMLX4 = cfg.planning.mlx4Experts && groupedReplayLayout(raw)
	cfg.planning.denseReplays = denseReplayLayout(raw)
	initial, err := MakePlan(host, model, nil, cfg)
	if err != nil {
		return startupPlan{}, err
	}
	fallbackConfig := cfg
	fallbackConfig.planning.slotCeiling = provisionalSlotLimit(cfg.planning.profile)
	fallback, err := MakePlan(host, model, nil, fallbackConfig)
	if err != nil {
		return startupPlan{}, err
	}
	report := startupPlan{Plan: fallback, Host: host, Model: model, Profile: cfg.planning.profile, Source: "off", KVType: "f16"}
	if cfg.planning.q4Values {
		report.KVType = "q8q4"
	} else if cfg.planning.q8KV {
		report.KVType = "q8"
	} else if cfg.planning.reconstructedMLA {
		report.KVType = "f16-reconstructed"
	}
	if cfg.planning.calibrate == calibrationOff {
		return report, nil
	}
	report.Source = "bandwidth fallback"
	if initial.ExpertSlots > 0 {
		// Step times depend on the experts that happen to be in memory.
		report.Source = "off: experts are read on demand"
		return report, nil
	}
	if (!model.Batchable && !cfg.planning.q8KV) || initial.MaxContext < 12 {
		return report, nil
	}
	report.CachePath, err = setupCalibrationCache(raw, path, host, cfg)
	if err != nil {
		fmt.Fprintf(atLevel(log, logWarning), "gollama: warning: calibration cache unavailable: %v\n", err)
	}
	var record *calibrationRecord
	if report.CachePath != "" && cfg.planning.calibrate != calibrationForce {
		record = cachedStartupCalibration(report.CachePath, log)
		if record != nil {
			report.Source = "cache"
		}
	}
	var measured *gpu.Calibration
	if record != nil {
		report.cache = *record
		measured = record.Calibration
		cfg.planning.observed = record.Observed
		cfg.planning.calibratedPool = record.PoolBytes
	}
	if measured == nil {
		switch {
		case host.GPUUtilization > 10:
			report.Source = "provisional: GPU busy"
			if len(cfg.planning.observed) == 0 {
				return report, nil
			}
			report.Source = "observed cache"
		default:
			deadline := time.Now().Add(cfg.planning.calibrateBudget)
			measured, err = probeCalibration(ctx, raw, cfg, initial, host, model, tokenizer, log)
			if ctx.Err() != nil {
				return startupPlan{}, ctx.Err()
			}
			if err != nil && !errors.Is(err, context.DeadlineExceeded) {
				fmt.Fprintf(atLevel(log, logWarning), "gollama: warning: calibration fell back to bandwidth estimates: %v\n", err)
			}
			switch {
			case cacheableCalibration(measured):
				report.Source = "fresh"
				report.cache.Calibration = measured
			case measured != nil:
				report.Source = "provisional"
			case len(cfg.planning.observed) > 0:
				report.Source = "observed cache"
			}
			if err := report.refreshAfterCalibration(ctx, fallbackConfig, deadline, hwprobe.Probe); err != nil {
				return startupPlan{}, err
			}
			host = report.Host
		}
	}
	hasTiming := measured != nil && slices.ContainsFunc(measured.Decode, func(sample gpu.DecodeTiming) bool {
		return !sample.Estimated && sample.Step > 0
	})
	if measured != nil {
		report.Measurement = measured.Duration
	}
	if !hasTiming && len(cfg.planning.observed) == 0 {
		return report, nil
	}
	// Estimates fill gaps inside the measured range. Keep a conservative
	// fallback if the probe could only measure the single-stream anchor.
	width := measuredConcurrency(measured, cfg.planning.observed)
	if width < 2 {
		width = fallbackConfig.planning.slotCeiling
	}
	cfg.planning.slotCeiling = width
	chosen, err := MakePlan(host, model, measured, cfg)
	if err != nil {
		fmt.Fprintf(atLevel(log, logWarning), "gollama: warning: calibrated allocation did not fit: %v\n", err)
		report.Source = "bandwidth fallback"
		report.cache = calibrationRecord{}
		return report, nil
	}
	if report.Source == "fresh" && cfg.automaticPool() {
		// The largest pool of today rarely fits again tomorrow. Plan as if
		// free memory had dropped a little, which leaves headroom.
		settled, tighter := cfg, host
		settled.planning.calibratedPool = chosen.PoolBytes
		tighter.HostAvailable -= 16 << 20
		if p, err := MakePlan(tighter, model, measured, settled); err == nil && p.Capacity == chosen.Capacity {
			chosen = p
		}
	}
	report.Plan = chosen
	if err := report.saveStartupCalibration(cfg); err != nil {
		fmt.Fprintf(atLevel(log, logWarning), "gollama: warning: could not write calibration cache: %v\n", err)
	}
	return report, nil
}

func (s *startupPlan) saveStartupCalibration(cfg settings) error {
	if s.CachePath == "" {
		return nil
	}
	// Only write a cache hit to anchor a larger automatic pool, or one that
	// is a little smaller. A large drop comes from another program.
	drop := s.cache.PoolBytes - s.Plan.PoolBytes
	moved := s.Source == "cache" && cfg.automaticPool() && s.Plan.PoolBytes > 0 && drop != 0 && drop < 2*poolTolerance(s.cache.PoolBytes)
	if s.Source != "fresh" && !moved {
		return nil
	}
	unlock, err := lockCalibration(s.CachePath)
	if err != nil {
		return err
	}
	defer unlock()
	if moved {
		latest, err := readCalibration(s.CachePath)
		if err != nil || latest == nil || latest.PoolBytes != s.cache.PoolBytes {
			return err
		}
		s.cache = *latest
	} else if cfg.planning.calibrate != calibrationForce {
		// A running server may have saved observations during the probe.
		if latest, err := readCalibration(s.CachePath); err == nil && latest != nil {
			s.cache.Observed = latest.Observed
		}
	}
	if cfg.automaticPool() {
		s.cache.PoolBytes = s.Plan.PoolBytes
	}
	return writeCalibration(s.CachePath, s.cache)
}

func (s *startupPlan) refreshMemory(current hwprobe.Host, cfg settings) error {
	// Use a fresh budget after closing the temporary decoder. Keep the
	// pre-calibration utilization and power identity with the measurements.
	s.Host.MetalBudget = current.MetalBudget
	s.Host.MetalAllocated = current.MetalAllocated
	s.Host.HostAvailable = current.HostAvailable
	plan, err := MakePlan(s.Host, s.Model, nil, cfg)
	if err == nil {
		s.Plan = plan
	}
	return err
}

// Host VM statistics can include the temporary decoder for up to a second
// after Metal releases it. Retry a failed fit, or a smaller successful fit
// while calibration still has time. Always use the most recent budget.
func (s *startupPlan) refreshAfterCalibration(ctx context.Context, cfg settings, deadline time.Time, probe func() (hwprobe.Host, error)) error {
	const retries = 5
	const interval = 250 * time.Millisecond
	before := s.Plan
	for attempt := 0; ; attempt++ {
		current, err := probe()
		if err != nil {
			return fmt.Errorf("gollama: refresh Metal memory after calibration: %w", err)
		}
		err = s.refreshMemory(current, cfg)
		if attempt == retries {
			return err
		}
		if err == nil {
			reduced := s.Plan.Capacity < before.Capacity || s.Plan.MaxContext < before.MaxContext || s.Plan.PoolTokens < before.PoolTokens
			if !reduced || time.Until(deadline) < interval {
				return nil
			}
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(interval):
		}
	}
}

func cachedStartupCalibration(path string, log io.Writer) *calibrationRecord {
	record, err := readCalibration(path)
	if err != nil {
		fmt.Fprintf(atLevel(log, logWarning), "gollama: warning: ignoring calibration cache: %v\n", err)
	}
	return record
}
func setupCalibrationCache(raw *gguf.RawFileHandle, path string, host hwprobe.Host, cfg settings) (string, error) {
	cache, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	key, err := makeCalibrationKey(raw, path, host, cfg)
	if err != nil {
		return "", err
	}
	return key.file(cache)
}

const provisionalServingSlots = 4

func provisionalSlotLimit(profile string) int {
	if profile == "latency" {
		return 1
	}
	return provisionalServingSlots
}

func measuredConcurrency(measured *gpu.Calibration, observed []decodeObservation) int {
	width := 0
	if measured != nil {
		for _, sample := range measured.Decode {
			if sample.Step > 0 && !sample.Estimated {
				width = max(width, sample.Streams)
			}
		}
	}
	for _, sample := range observed {
		if sample.Samples >= matureDecodeSamples && sample.Step > 0 {
			width = max(width, sample.Streams)
		}
	}
	return width
}

// The largest standalone timing in the calibration grid.
const maxCalibrationPromptRows = 1024

func calibrationProbePlan(plan Plan, model gpu.ModelMemory, cfg settings, budget int64) (Plan, error) {
	probe := plan
	probe.replayBudget = 0
	probe.shareReplayKV = false
	probe.Capacity = min(64, plan.Capacity)
	// Leave a page for the timed steps following the 16K midpoint.
	probe.MaxContext = min(16*1024+32, plan.MaxContext)
	probe.Speculation = gpu.SpeculativeAuto
	req := gpu.MetalMemoryRequest{Slots: probe.Capacity, Context: probe.MaxContext, Q8: cfg.planning.q8KV, Q4Values: cfg.planning.q4Values, Budget: budget}
	if plan.PoolTokens > 0 {
		// The long anchor and short grid reuse the same pages. Allow
		// every probe slot to cross the page boundary at 512 tokens.
		// The paged pool commits memory only as the grid reaches it.
		spare := plan.PoolTokens - int64(plan.MaxContext)
		shortGrid := int64(min(admissionProbeContext, plan.MaxContext)+32) * int64(probe.Capacity)
		req.Paged = true
		req.PoolTokens = min(plan.PoolTokens, max(int64(probe.MaxContext), shortGrid, spare))
		// Size by tokens first. A byte cap would truncate the last partial page.
		fit, err := model.PlanMetalMemory(req)
		if err != nil {
			return Plan{}, err
		}
		probe.PoolTokens, probe.PoolBytes = fit.PoolTokens, fit.PoolBytes
	}
	// No separate draft or media decoder is open during calibration.
	// Charge the probe's own KV layout and the first row before sizing
	// additional scratch. A mixed step can add one decode to 1024 rows.
	base, err := model.MinimumMetalBudget(req)
	if err != nil {
		return Plan{}, err
	}
	if base > budget {
		return Plan{}, fmt.Errorf("gollama: calibration needs %d more bytes", base-budget)
	}
	spare := budget - base
	probe.TokenBudget = cfg.explicitTokenBudget()
	rows := probe.TokenBudget
	if rows == 0 {
		rows = maxCalibrationPromptRows + 1
	}
	if model.ScratchPerRow > 0 {
		if int64(rows-1) > spare/model.ScratchPerRow {
			rows = 1 + int(spare/model.ScratchPerRow)
			probe.TokenBudget = rows
		}
		spare -= int64(rows-1) * model.ScratchPerRow
	}
	// Measure physical prompt tiles at the width budgeted for the probe.
	probe.PrefillChunk = min(rows, maxCalibrationPromptRows)
	probe.WeightCacheBytes = spare
	return probe, nil
}

func probeCalibration(ctx context.Context, raw *gguf.RawFileHandle, cfg settings, plan Plan, host hwprobe.Host,
	model gpu.ModelMemory, tokenizer serve.Tokenizer, log io.Writer) (*gpu.Calibration, error) {
	ctx, cancel := context.WithTimeout(ctx, cfg.planning.calibrateBudget)
	defer cancel()
	// Synthetic probe pages must never be published to the serving cache.
	cfg.cacheDisk = ""
	margin, err := cfg.fitMargin()
	if err != nil {
		return nil, err
	}
	probePlan, err := calibrationProbePlan(plan, model, cfg, memoryBudget(host, model, margin))
	if err != nil {
		return nil, err
	}
	dec, err := openPlannedDecoder(raw, cfg, probePlan, false)
	if err != nil {
		return nil, err
	}
	defer dec.Close()
	sampleGPU := func() int {
		sample, err := hwprobe.Probe()
		if err != nil {
			return -1
		}
		return sample.GPUUtilization
	}
	var prompt []int
	if tokenizer != nil {
		prompt = tokenizer.Encode(calibrationPrompt)
	}
	// The probe decoder always uses auto. The serving plan determines
	// whether a lookup comparison can influence the selected mode.
	tokens, lookup := calibrationInputs(prompt, model.RoutedDecode(), plan.Speculation)
	var cacheBudget int64
	if memory, err := hwprobe.Probe(); err == nil {
		cacheBudget = min(probePlan.WeightCacheBytes, memoryBudget(memory, gpu.ModelMemory{}, margin))
	}
	throughput := 0.8 * peakMetalBandwidth(host)
	measurements, err := gpu.Calibrate(ctx, dec, gpu.CalibrationConfig{
		Capacity: probePlan.Capacity, Budget: cfg.planning.calibrateBudget, TokenBudget: probePlan.TokenBudget,
		Tokens:         tokens,
		InitialCost:    model.DecodeCost(nil, throughput, cfg.planning.q8KV),
		GPUUtilization: sampleGPU, SpeculationPrompt: lookup, WeightCacheBudget: cacheBudget,
		Progress: func(timing gpu.DecodeTiming) {
			source := "measured"
			if timing.Estimated {
				source = "estimated"
			}
			fmt.Fprintf(log, "gollama: calibration %d stream(s), %d KV tokens, %s (%s)\n", timing.Streams, timing.KVTokens, timing.Step.Round(time.Microsecond), source)
		},
	})
	if err != nil {
		if !errors.Is(err, context.DeadlineExceeded) || len(measurements.Decode) == 0 {
			return nil, err
		}
		measurements.Provisional = true
	}
	return &measurements, nil
}

// Distinct prompt tokens avoid routing every probe stream to the same
// experts. Keep the first token as the common single-stream anchor.
func calibrationInputs(prompt []int, routed bool, mode gpu.SpeculativeMode) (tokens []int32, lookup []int) {
	limit := 1
	if routed {
		limit = maxMetalSlots
	}
	tokens = make([]int32, 0, min(len(prompt), limit))
	for _, token := range prompt {
		if token >= 0 && token <= math.MaxInt32 && !slices.Contains(tokens, int32(token)) {
			tokens = append(tokens, int32(token))
			if len(tokens) == limit {
				break
			}
		}
	}
	if mode == gpu.SpeculativeAuto {
		lookup = prompt
	}
	return tokens, lookup
}

const calibrationPrompt = `Repeat this Go function verbatim, beginning with func. Do not add a fence.
func sum(values []int) int {
	total := 0
	for _, value := range values {
		total += value
	}
	return total
}

func sum(values []int) int {
	total := 0
	for _, value := range values {
		total += value
	}
	return total
}

func sum(values []int) int {
`
