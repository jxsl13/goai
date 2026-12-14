package main

import (
	"context"
	"errors"
	"fmt"
	"io"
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
	KVType      string
}

func makeStartupPlan(ctx context.Context, raw *gguf.RawFileHandle, path string, cfg settings, tokenizer serve.Tokenizer, log io.Writer) (startupPlan, error) {
	host, err := hwprobe.Probe()
	if err != nil {
		return startupPlan{}, fmt.Errorf("llama.go: inspect Metal host: %w", err)
	}
	model, err := gpu.ProfileGGUF(raw)
	if err != nil {
		return startupPlan{}, err
	}
	initial, err := MakePlan(host, model, nil, cfg)
	if err != nil {
		return startupPlan{}, err
	}
	fallbackConfig := cfg
	if cfg.planning.profile == "latency" {
		fallbackConfig.planning.provisionalSlots = 1
	} else {
		// Avoid allocating recurrent slots for concurrency never measured on
		// this device. Four was the serving default before calibration.
		fallbackConfig.planning.provisionalSlots = 4
	}
	fallback, err := MakePlan(host, model, nil, fallbackConfig)
	if err != nil {
		return startupPlan{}, err
	}
	report := startupPlan{Plan: fallback, Host: host, Model: model, Profile: cfg.planning.profile, Source: "off", KVType: "f16"}
	if cfg.planning.q8KV {
		report.KVType = "q8"
	}
	if cfg.planning.calibrate == calibrationOff {
		return report, nil
	}
	report.Source = "bandwidth fallback"
	if (!model.Batchable && !cfg.planning.q8KV) || initial.MaxContext < 12 {
		return report, nil
	}
	report.CachePath, err = setupCalibrationCache(raw, path, host, cfg)
	if err != nil {
		fmt.Fprintf(log, "llama.go: warning: calibration cache unavailable: %v\n", err)
	}
	var measured *gpu.Calibration
	if report.CachePath != "" && cfg.planning.calibrate != calibrationForce {
		measured = cachedStartupCalibration(report.CachePath, log)
		if measured != nil {
			report.Source = "cache"
		}
	}
	if measured == nil {
		switch {
		case host.GPUUtilization > 10:
			report.Source = "provisional: GPU busy"
			return report, nil
		default:
			measured, err = probeCalibration(ctx, raw, cfg, initial, host, model, tokenizer, log)
			if ctx.Err() != nil {
				return startupPlan{}, ctx.Err()
			}
			if err != nil && !errors.Is(err, context.DeadlineExceeded) {
				fmt.Fprintf(log, "llama.go: warning: calibration fell back to bandwidth estimates: %v\n", err)
			}
			if measured == nil {
				return report, nil
			}
		}
		report.Source = "fresh"
		if measured.Provisional {
			report.Source = "provisional"
		}
	}
	report.Measurement = measured.Duration
	if !slices.ContainsFunc(measured.Decode, func(sample gpu.DecodeTiming) bool { return !sample.Estimated && sample.Step > 0 }) {
		return report, nil
	}
	chosen, err := MakePlan(host, model, measured, cfg)
	if err != nil {
		fmt.Fprintf(log, "llama.go: warning: calibrated allocation did not fit: %v\n", err)
		report.Source = "bandwidth fallback"
		return report, nil
	}
	report.Plan = chosen
	if report.Source == "fresh" && report.CachePath != "" {
		if err := writeCalibration(report.CachePath, measured); err != nil {
			fmt.Fprintf(log, "llama.go: warning: could not write calibration cache: %v\n", err)
		}
	}
	return report, nil
}

func cachedStartupCalibration(path string, log io.Writer) *gpu.Calibration {
	measurement, err := readCalibration(path)
	if err != nil {
		fmt.Fprintf(log, "llama.go: warning: ignoring calibration cache: %v\n", err)
	}
	return measurement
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

func probeCalibration(ctx context.Context, raw *gguf.RawFileHandle, cfg settings, plan Plan, host hwprobe.Host,
	model gpu.ModelMemory, tokenizer serve.Tokenizer, log io.Writer) (*gpu.Calibration, error) {
	ctx, cancel := context.WithTimeout(ctx, cfg.planning.calibrateBudget)
	defer cancel()
	probePlan := plan
	probePlan.Capacity = min(64, plan.Capacity)
	probePlan.MaxContext = min(16384, plan.MaxContext)
	probePlan.Speculation = gpu.SpeculativeAuto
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
	token := int32(0)
	if len(prompt) > 0 {
		token = int32(prompt[0])
	}
	var cacheBudget int64
	if memory, err := hwprobe.Probe(); err == nil {
		cacheBudget = max(0, min(memory.HostAvailable, memory.MetalBudget-memory.MetalAllocated)-max(gib, memory.PhysicalRAM/10))
	}
	throughput := 0.8 * peakMetalBandwidth(host)
	measurements, err := gpu.Calibrate(ctx, dec, gpu.CalibrationConfig{
		Capacity: probePlan.Capacity, Token: token, Budget: cfg.planning.calibrateBudget,
		WeightStep:     time.Duration(float64(max(model.Weights, model.MetalWeights)) / throughput * float64(time.Second)),
		KVTokenNanos:   float64(model.KVBytes(cfg.planning.q8KV)) / throughput * float64(time.Second),
		GPUUtilization: sampleGPU, SpeculationPrompt: prompt, WeightCacheBudget: cacheBudget,
		Progress: func(timing gpu.DecodeTiming) {
			source := "measured"
			if timing.Estimated {
				source = "estimated"
			}
			fmt.Fprintf(log, "llama.go: calibration %d stream(s), %d KV tokens, %s (%s)\n", timing.Streams, timing.KVTokens, timing.Step.Round(time.Microsecond), source)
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
