package gpu

import (
	"context"
	"errors"
	"io"
	"slices"
	"time"
)

func (r calibrationRun) speculation(cal *Calibration, cfg CalibrationConfig, fit DecodeCost) error {
	lookup, ok := r.dec.(lookupBatchDecoder)
	prompt := cfg.SpeculationPrompt
	if len(prompt) == 0 || !ok || !lookup.supportsLookup() {
		return nil
	}
	count := min(64, r.dec.Ctx()-len(prompt))
	if count < 2*servingNgramTokens {
		return nil
	}
	// These requests do not share prefixes. Each stream needs private
	// pages through its last input, including all but the last output.
	// Otherwise the scheduler can serialize a nominally concurrent sample.
	capacity := cfg.Capacity
	if r.poolPages > 0 {
		capacity = min(capacity, r.poolPages/metalKVPages(len(prompt)+count-1))
	}
	if r.tokenBudget > 0 {
		// Leave at least one row for speculative verification.
		capacity = min(capacity, r.tokenBudget-1)
	}
	for _, width := range [...]int{1, 4, 8, 16, 32} {
		if width > capacity {
			break
		}
		step := fit.StepTime(width, width*(len(prompt)+count))
		// Allow for two matched arms, including prompt evaluation and a
		// speculative verification step that costs more than ordinary decode.
		if !r.hasSamples(step, 3*(count+len(prompt)/16)) {
			break
		}
		ordinary, _, ordinaryTime, err := r.speculationSample(prompt, count, width, SpeculativeOff)
		if err != nil {
			return err
		}
		if ordinaryTime == 0 {
			break
		}
		adaptive, proposed, adaptiveTime, err := r.speculationSample(prompt, count, width, SpeculativeAuto)
		if err != nil {
			return err
		}
		if adaptiveTime == 0 {
			break
		}
		matches := true
		for i, tokens := range ordinary {
			matches = matches && len(tokens) == count && slices.Equal(tokens, adaptive[i])
		}
		cal.Speculation = append(cal.Speculation, SpeculationTiming{
			Streams: width, Proposed: proposed, Ordinary: ordinaryTime, Adaptive: adaptiveTime, MatchesOutput: matches,
		})
	}
	return nil
}

func (r calibrationRun) speculationSample(prompt []int, count, width int, mode SpeculativeMode) ([][]int, int, time.Duration, error) {
	ctx, cancel := context.WithDeadline(r.ctx, r.deadline.Add(-r.reserve))
	defer cancel()
	scheduler, err := newBatchScheduler(r.dec, BatchSchedulerConfig{TokenBudget: r.tokenBudget, Speculative: mode, LookupLimit: width + 1})
	if err != nil {
		return nil, 0, 0, err
	}
	scheduler.borrowed = true
	inputs := make([]*BatchStream, 0, width)
	for range width {
		stream, err := scheduler.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: count})
		if err != nil {
			go scheduler.run()
			scheduler.Close()
			if ctx.Err() != nil && r.ctx.Err() == nil {
				return nil, 0, 0, nil
			}
			return nil, 0, 0, err
		}
		// Keep every request runnable while collecting outputs on this goroutine.
		stream.tokens = make(chan BatchToken, count)
		inputs = append(inputs, stream)
	}
	go scheduler.run()
	defer scheduler.Close()

	first, err := inputs[0].Next(ctx)
	if err != nil {
		if ctx.Err() != nil && r.ctx.Err() == nil {
			return nil, 0, 0, nil
		}
		return nil, 0, 0, err
	}
	// The first output includes prefill. Time the remaining outputs, but
	// include the first ID in the parity test.
	return r.collectSpeculation(ctx, inputs, count, first)
}

func (r calibrationRun) collectSpeculation(ctx context.Context, inputs []*BatchStream, count int, first int) ([][]int, int, time.Duration, error) {
	started := r.now()
	outputs := make([][]int, len(inputs))
	proposed := 0
	for i, stream := range inputs {
		output := make([]int, 0, count)
		if i == 0 {
			output = append(output, first)
		}
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				if ctx.Err() != nil && r.ctx.Err() == nil {
					return nil, 0, 0, nil
				}
				return nil, 0, 0, err
			}
			output = append(output, token)
		}
		outputs[i] = output
		proposed += stream.SpeculationStats().Proposed
	}
	// Zero means no sample; a run below the clock's resolution took 1ns.
	return outputs, proposed, max(r.now().Sub(started), time.Nanosecond), nil
}
