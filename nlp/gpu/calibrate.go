package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

const (
	calibrationWarm  = 3
	calibrationRuns  = 9
	calibrationSteps = calibrationWarm + calibrationRuns
	calibrationMid   = calibrationWarm + calibrationRuns/2

	// The anchor may move this far, or up to calibrationWarmed if a second
	// look stays within that limit too.
	calibrationSteady = 0.03
	calibrationWarmed = 0.06
)

// CalibrationConfig describes a timing-only probe on a fresh batch decoder.
type CalibrationConfig struct {
	// Capacity is the maximum number of concurrent sequences in the decoder.
	Capacity int
	// TokenBudget caps the total prompt and decode rows per probe step.
	// Zero uses the full calibration grid.
	TokenBudget int
	// Tokens supplies valid vocabulary IDs for decode and prefill timings.
	// A batch cycles through the list. An empty list uses token zero.
	Tokens []int32
	// Budget defaults to twenty seconds.
	Budget time.Duration
	// InitialCost estimates decode steps before any measurements exist.
	InitialCost DecodeCost
	// Progress, when supplied, receives the completed decode grid points.
	Progress func(DecodeTiming)
	// GPUUtilization samples the percentage of GPU activity, or -1 if unavailable.
	GPUUtilization func() int
	// SpeculationPrompt supplies matched tokens for ordinary and adaptive generation.
	SpeculationPrompt []int
	// WeightCacheBudget is the memory available to experiment with expansion.
	// A zero budget skips the cache probe.
	WeightCacheBudget int64
}

// Calibrate times the batch decoder with synthetic inputs. It requires exclusive
// access and releases its sequences before returning. Start production requests
// on a fresh decoder so that probe state and allocated pages are discarded.
func Calibrate(ctx context.Context, dec gpudecode.BatchedLlama, cfg CalibrationConfig) (Calibration, error) {
	return calibrate(ctx, dec, cfg, time.Now)
}

type calibrationRun struct {
	ctx         context.Context
	now         func() time.Time
	deadline    time.Time
	reserve     time.Duration
	tokenBudget int
	poolPages   int // zero for decoders without a shared KV pool
	dec         gpudecode.BatchedLlama
	positioner  gpudecode.Positioner
	tokens      []int32
}

type calibrationPoint struct {
	streams  int
	position int
}

func calibrate(ctx context.Context, dec gpudecode.BatchedLlama, cfg CalibrationConfig, now func() time.Time) (cal Calibration, err error) {
	positioner, ok := dec.(gpudecode.Positioner)
	if !ok {
		return cal, errors.New("nlp/gpu: calibration requires a decoder that can position fresh sequences")
	}
	initial := cfg.InitialCost
	if cfg.Capacity < 1 || cfg.TokenBudget < 0 || cfg.Budget < 0 || initial.weightNanos < 0 || initial.kvTokenNanos < 0 ||
		cfg.WeightCacheBudget < 0 || math.IsNaN(initial.kvTokenNanos) || math.IsInf(initial.kvTokenNanos, 0) ||
		math.IsNaN(initial.weightNanos) || math.IsInf(initial.weightNanos, 0) ||
		slices.ContainsFunc(cfg.Tokens, func(token int32) bool { return token < 0 }) {
		return cal, errors.New("nlp/gpu: invalid calibration configuration")
	}
	if cfg.TokenBudget > 0 {
		cfg.Capacity = min(cfg.Capacity, cfg.TokenBudget)
	}
	if cfg.Budget == 0 {
		cfg.Budget = 20 * time.Second
	}
	start := now()
	deadline := start.Add(cfg.Budget)
	if requested, ok := ctx.Deadline(); ok && requested.Before(deadline) {
		deadline = requested
	}
	tokens := cfg.Tokens
	if len(tokens) == 0 {
		tokens = []int32{0}
	}
	run := calibrationRun{ctx: ctx, now: now, deadline: deadline, dec: dec, positioner: positioner,
		tokens: tokens, tokenBudget: cfg.TokenBudget}
	defer func() {
		cal.Duration = now().Sub(start)
		cal.Provisional = cal.Provisional || cal.Duration > cfg.Budget
	}()
	cal.GPUUtilizationBefore, cal.GPUUtilizationAfter = -1, -1
	if cfg.GPUUtilization != nil {
		cal.GPUUtilizationBefore = cfg.GPUUtilization()
	}
	contextLimit := dec.Ctx()
	if contextLimit < calibrationSteps {
		return cal, fmt.Errorf("nlp/gpu: calibration needs at least %d context tokens", calibrationSteps)
	}
	if batch, ok := dec.(*batchedMetalDecoder); ok && batch.paged != nil {
		run.poolPages = batch.paged.layout.pages
	}
	grid := cfg.grid(contextLimit, run.poolPages)
	initial.weightNanos = max(initial.weightNanos, float64(time.Millisecond))
	fit := initial
	// Positioning over uncomputed KV is sufficient for the cost grid.
	// A screened head, however, can rescore a different number of logits
	// once those pages hold earlier probe results. Start its drift checks
	// with identical empty histories and keep them out of the cost fit.
	anchor := grid[0]
	var opening time.Duration
	if d, ok := dec.(interface{ needsEmptyCalibrationAnchor() bool }); ok && d.needsEmptyCalibrationAnchor() && anchor.position > 0 {
		empty := calibrationPoint{streams: 1}
		estimate := initial.StepTime(1, anchor.kvTokens())
		// Leave room for the first grid point and a closing measurement.
		if run.hasSamples(estimate, 3*calibrationSteps) {
			anchor = empty
			opening, err = run.decode(anchor, estimate)
			if err != nil {
				return cal, err
			}
		}
	}
	cal.Decode = make([]DecodeTiming, len(grid))
	for i, point := range grid {
		cal.Decode[i] = DecodeTiming{Streams: point.streams, KVTokens: point.kvTokens(), Estimated: true}
	}
	if cal.GPUUtilizationBefore > 10 {
		// Avoid starting synchronous GPU work behind an existing workload.
		cal.GPUUtilizationAfter = cfg.GPUUtilization()
		cal.Provisional = true
		fillCalibrationEstimates(cal.Decode, fit, cfg.Progress)
		return cal, ctx.Err()
	}
	prefiller, hasPrefill := dec.(gpudecode.BatchedLlamaPrefiller)
	for i, point := range grid {
		// The first decode may fault in the entire checkpoint. Give the
		// single-stream anchors the full deadline so the drift check and
		// KV slope survive a cold start. Reserve the last third for prompt
		// probes when adding wider batches.
		if hasPrefill && point.streams > 1 {
			run.deadline = start.Add(deadline.Sub(start) / 3 * 2)
		}
		sample := &cal.Decode[i]
		estimate := fit.StepTime(point.streams, sample.KVTokens)
		sample.Step, err = run.decode(point, estimate)
		if err != nil {
			return cal, err
		}
		if sample.Step > 0 {
			sample.Estimated = false
			fit = initial.fit(cal.Decode[:i+1])
			if i == 0 {
				run.reserve = 2 * calibrationSteps * min(sample.Step, cfg.Budget/(2*calibrationSteps))
			}
			if cfg.Progress != nil {
				cfg.Progress(*sample)
			}
		}
	}
	run.deadline = deadline
	if hasPrefill {
		if err := run.prompts(&cal, prefiller, cfg.Capacity, contextLimit, fit.StepTime(1, grid[0].kvTokens())); err != nil {
			return cal, err
		}
	}
	if err := run.speculation(&cal, cfg, fit); err != nil {
		return cal, err
	}
	if hasPrefill {
		if err := run.weightCache(&cal, prefiller, cfg.WeightCacheBudget); err != nil {
			return cal, err
		}
	}
	run.reserve = 0
	last, err := run.decode(anchor, fit.StepTime(1, anchor.kvTokens()))
	if err != nil {
		return cal, err
	}
	first := cal.Decode[0].Step
	if anchor != grid[0] {
		first = opening
	}
	if cfg.GPUUtilization != nil {
		cal.GPUUtilizationAfter = cfg.GPUUtilization()
	}
	cal.Provisional = first == 0 || last == 0 || calibrationDrift(first, last) > calibrationSteady
	if first > 0 && last > 0 && cal.Provisional && calibrationDrift(first, last) <= calibrationWarmed {
		// Twenty seconds of load warm the GPU and slow it by a few percent.
		// Another program slows it much more, or not for this long.
		// The reserve above covers this second look.
		again, err := run.decode(anchor, last)
		if err != nil {
			return cal, err
		}
		cal.Provisional = again == 0 || calibrationDrift(first, again) > calibrationWarmed
	}
	cal.Provisional = cal.Provisional || cal.Decode[0].Estimated
	fillCalibrationEstimates(cal.Decode, fit, cfg.Progress)
	return cal, ctx.Err()
}

// calibrationDrift is the relative change between two anchor steps.
func calibrationDrift(first, last time.Duration) float64 {
	return math.Abs(float64(last-first)) / float64(first)
}

func fillCalibrationEstimates(points []DecodeTiming, fit DecodeCost, progress func(DecodeTiming)) {
	for i, point := range points {
		if point.Estimated {
			points[i].Step = fit.StepTime(point.Streams, point.KVTokens)
			if progress != nil {
				progress(points[i])
			}
		}
	}
}

func (cfg CalibrationConfig) grid(contextLimit, poolPages int) []calibrationPoint {
	// The middle timed step starts after seven increments. Keep enough
	// room for all twelve calls even at the decoder's context limit.
	short := min(512-calibrationMid, contextLimit-calibrationSteps)
	long := min(16*1024-calibrationMid, contextLimit-calibrationSteps)
	var grid []calibrationPoint
	// Crossing 16 rows can cost much more than linear interpolation
	// predicts. Measure 32 first so the jump at 17 does not inflate
	// the estimate used to budget all the wider probes.
	widths := []int{1, 2, 4, 8, 16, 32, 17, 64}
	// A 12-row limit, for example, must not leave the planner with
	// eight as its widest measured batch.
	if cfg.TokenBudget > 0 && cfg.TokenBudget < 64 && !slices.Contains(widths, cfg.TokenBudget) {
		widths = append(widths, cfg.TokenBudget)
		// Linear interpolation can hide the cost of opening a second
		// eight-row tile. Probe its first row when the budget leaves
		// at least half the tile unused.
		if cfg.TokenBudget > 9 && cfg.TokenBudget <= 12 {
			widths = append(widths, 9)
		}
	}
	for _, width := range widths {
		if width > cfg.Capacity {
			continue
		}
		// Share whole pages evenly and leave room for every step.
		// With 512 tokens per stream the midpoint moves to 507.
		// If a stream cannot get a page, retain the point as an estimate.
		available := poolPages / width * metalKVPageTokens
		position := short
		if available >= calibrationSteps {
			position = min(position, available-calibrationSteps)
		}
		grid = append(grid, calibrationPoint{width, position})
		// Take the narrow long anchor early so budget-limited runs can fit
		// the KV slope before they reach the wide points.
		if long > short && (width == 1 || width == 4 || width == 16) {
			// Avoid fitting a slope from nearly identical contexts.
			position := long
			if available >= 2*(short+calibrationMid) {
				position = min(position, available-calibrationSteps)
			}
			grid = append(grid, calibrationPoint{width, position})
		}
	}
	return grid
}

func (p calibrationPoint) kvTokens() int {
	return p.streams * (p.position + calibrationMid)
}

func (r calibrationRun) hasTime(estimate time.Duration) bool {
	return r.hasSamples(estimate, 1)
}

func (r calibrationRun) hasSamples(estimate time.Duration, count int) bool {
	remaining := r.deadline.Sub(r.now()) - r.reserve
	return r.ctx.Err() == nil && remaining > 0 && estimate >= 0 && estimate <= remaining/time.Duration(count)
}

func (r calibrationRun) decode(point calibrationPoint, estimate time.Duration) (time.Duration, error) {
	if !r.hasSamples(estimate, calibrationSteps) {
		return 0, nil
	}
	active := make([]gpudecode.BatchSequence, 0, point.streams)
	defer func() {
		for _, seq := range active {
			seq.Release()
		}
	}()
	for range point.streams {
		seq := r.dec.NewSequence()
		if seq == nil {
			return 0, nil
		}
		active = append(active, seq)
	}
	err := r.position(active, point.position)
	if errors.Is(err, errMetalKVPoolExhausted) {
		return 0, nil
	}
	if err != nil {
		return 0, err
	}
	tokens := r.sampleTokens(point.streams)
	return r.median(estimate, func() (time.Duration, error) {
		started := r.now()
		_, err := r.dec.Decode(active, tokens)
		return r.now().Sub(started), err
	})
}

func (r calibrationRun) sampleTokens(n int) []int32 {
	tokens := make([]int32, n)
	for i := range tokens {
		tokens[i] = r.tokens[i%len(r.tokens)]
	}
	return tokens
}

func (r calibrationRun) position(active []gpudecode.BatchSequence, position int) error {
	if batched, ok := r.dec.(interface {
		prepareCalibrationPositions([]gpudecode.BatchSequence, int, int) error
	}); ok {
		return batched.prepareCalibrationPositions(active, position, calibrationSteps)
	}
	for _, seq := range active {
		if err := r.positioner.AdvanceUncomputed(seq, position); err != nil {
			return err
		}
	}
	return nil
}

func (r calibrationRun) median(estimate time.Duration, sample func() (time.Duration, error)) (time.Duration, error) {
	var timed [calibrationRuns]time.Duration
	fastest := time.Duration(math.MaxInt64)
	for i := range calibrationSteps {
		if !r.hasTime(estimate) {
			return 0, nil
		}
		var elapsed time.Duration
		err := withBatchResources(r.dec, func() error {
			var sampleErr error
			elapsed, sampleErr = sample()
			return sampleErr
		})
		switch {
		case errors.Is(err, errMetalKVPoolExhausted):
			return 0, nil
		case err != nil:
			return 0, err
		}
		// Zero means no sample; a step below the clock's resolution took 1ns.
		elapsed = max(elapsed, time.Nanosecond)
		estimate = elapsed + elapsed/4
		if i < calibrationWarm {
			// A partial median is discarded. Allow for cold starts by
			// checking the fastest warmup before timing the whole set.
			fastest = min(fastest, elapsed)
			if i+1 == calibrationWarm && !r.hasSamples(fastest, calibrationRuns) {
				return 0, nil
			}
			continue
		}
		timed[i-calibrationWarm] = elapsed
	}
	slices.Sort(timed[:])
	return timed[len(timed)/2], nil
}
