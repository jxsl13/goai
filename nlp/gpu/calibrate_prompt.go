package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (r calibrationRun) prompts(cal *Calibration, prefill gpudecode.BatchedLlamaPrefiller, capacity, contextLimit int, decodeStep time.Duration) error {
	if r.tokenBudget > 0 {
		contextLimit = min(contextLimit, r.tokenBudget)
	}
	if r.poolPages == 1 {
		// Prompt and decode sequences cannot share a partial page.
		capacity = 1
	}
	mixed, _ := r.dec.(mixedBatchDecoder)
	var mixedRows int
	var wideFirst bool
	if preferred, ok := mixed.(interface{ promptProbeOrder() (int, bool) }); ok {
		mixedRows, wideFirst = preferred.promptProbeOrder()
	}
	shared, err := r.sharedPrompt(prefill, mixed, capacity, contextLimit, mixedRows, decodeStep)
	if err != nil {
		return err
	}
	estimate := calibrationSteps * min(decodeStep, r.deadline.Sub(r.now())/calibrationSteps)
	// A full tile avoids splitting concurrent prompts across two passes.
	// Keep the narrow probe first if the mixed measurement was incomplete
	// or the larger tile cannot fit the decoder.
	widths := [...]int{min(256, contextLimit), metalBatchTile, 1024}
	if wideFirst && shared.Mixed > 0 && contextLimit >= metalBatchTile &&
		(r.poolPages == 0 || metalKVPages(metalBatchTile) <= r.poolPages) {
		widths[0], widths[1] = widths[1], widths[0]
	}
	for i, rows := range widths {
		if rows > contextLimit || !r.hasTime(estimate) {
			break
		}
		groups := [][]int32{{r.tokens[0]}, r.sampleTokens(rows)}
		var prefillEstimate time.Duration
		prefillStep, err := r.median(estimate, func() (time.Duration, error) {
			elapsed, err := r.promptSample(prefill, mixed, groups, false)
			prefillEstimate = elapsed
			return elapsed, err
		})
		if err != nil {
			return err
		}
		if prefillStep > 0 {
			cal.Prompt = append(cal.Prompt, PromptTiming{Rows: rows, Prefill: prefillStep})
			prefillEstimate = prefillStep
		} else if i == 0 && rows == metalBatchTile {
			// A wide warmup can leave enough time for a complete narrow median.
			continue
		} else if shared.Mixed > 0 || capacity < 2 || len(cal.Prompt) != 0 || prefillEstimate <= 0 {
			break
		}
		if capacity > 1 {
			// When the first tile cannot finish, use its last sample
			// only to budget a smaller mixed probe. Never publish a
			// partial median as a standalone prefill measurement.
			mixedRows, estimate := r.mixedProbeSize(rows, prefillEstimate, decodeStep)
			if r.tokenBudget > 0 {
				mixedRows = min(mixedRows, r.tokenBudget-1)
			}
			if r.poolPages > 0 && metalKVPages(mixedRows) >= r.poolPages {
				// Leave the active sequence at least one page.
				mixedRows = (r.poolPages - 1) * metalKVPageTokens
			}
			if mixedRows == 0 || shared.Mixed > 0 && mixedRows <= defaultMixedPromptRows {
				break
			}
			groups[1] = groups[1][:mixedRows]
			duration, err := r.median(estimate, func() (time.Duration, error) {
				return r.promptSample(prefill, mixed, groups, true)
			})
			if err != nil {
				return err
			}
			if duration == 0 {
				break
			}
			if prefillStep == 0 || mixedRows != rows {
				cal.Prompt = append(cal.Prompt, PromptTiming{Rows: mixedRows, Active: 1, Mixed: duration})
				break
			}
			timing := &cal.Prompt[len(cal.Prompt)-1]
			timing.Active, timing.Mixed = 1, duration
		}
		estimate = 2 * prefillStep
		if i == 0 && rows == metalBatchTile {
			estimate = prefillStep
		}
		if !r.hasSamples(estimate, calibrationSteps) {
			break
		}
	}
	// Keep the first standalone sample first for the weight-cache probe.
	if shared.Mixed > 0 {
		cal.Prompt = append(cal.Prompt, shared)
	}
	return nil
}

// Probe a useful mixed width before standalone prompt measurements
// consume the startup budget. A decoder may share one forward pass or
// run the prompt and decode separately within the same iteration.
func (r calibrationRun) sharedPrompt(prefill gpudecode.BatchedLlamaPrefiller, mixed mixedBatchDecoder, capacity, contextLimit, width int, decodeStep time.Duration) (PromptTiming, error) {
	if mixed == nil || capacity < 2 || contextLimit < 2 || !r.hasSamples(decodeStep, calibrationSteps) {
		return PromptTiming{}, nil
	}
	// Reserve one token and at least one KV page for the active stream.
	if width <= 0 || width > contextLimit ||
		r.tokenBudget > 0 && width >= r.tokenBudget ||
		r.poolPages > 0 && metalKVPages(width) >= r.poolPages {
		limit := min(defaultMixedPromptRows, contextLimit)
		width = mixed.mixedPromptRows(1, limit, limit)
		if r.tokenBudget > 0 {
			width = min(width, r.tokenBudget-1)
		}
		if width <= 0 || width >= defaultMixedPromptRows || !mixed.canMix(1, width+1) {
			return PromptTiming{}, nil
		}
	}
	groups := [][]int32{{r.tokens[0]}, r.sampleTokens(width)}
	duration, err := r.median(decodeStep, func() (time.Duration, error) {
		return r.promptSample(prefill, mixed, groups, true)
	})
	if err != nil || duration == 0 {
		return PromptTiming{}, err
	}
	return PromptTiming{Rows: width, Active: 1, Mixed: duration}, nil
}

// A partial median is discarded. When the full mixed tile won't fit,
// estimate the scheduler's default chunk from the measured prefill rate.
// Keep the decode cost fixed while reducing the number of prompt rows.
func (r calibrationRun) mixedProbeSize(rows int, prefill, decode time.Duration) (int, time.Duration) {
	if r.hasSamples(prefill+decode, calibrationSteps) {
		return rows, prefill + decode
	}
	for width := min(rows, defaultMixedPromptRows); width > 0; width /= 2 {
		estimate := prefill/time.Duration(rows/width) + decode
		if r.hasSamples(estimate, calibrationSteps) {
			return width, estimate
		}
	}
	return 0, 0
}

func (r calibrationRun) promptSample(prefill gpudecode.BatchedLlamaPrefiller, mixed mixedBatchDecoder, groups [][]int32, includeDecode bool) (time.Duration, error) {
	prompt := r.dec.NewSequence()
	if prompt == nil {
		return 0, errMetalKVPoolExhausted
	}
	defer prompt.Release()
	if !includeDecode {
		started := r.now()
		err := cacheBatchPrompts(prefill, []gpudecode.BatchSequence{prompt}, groups[1:])
		return r.now().Sub(started), err
	}
	active := r.dec.NewSequence()
	if active == nil {
		return 0, errMetalKVPoolExhausted
	}
	defer active.Release()
	// Reserve the prompt pages before positioning the active sequence.
	// The timed decode appends one more token at this position.
	position := min(512, r.dec.Ctx()-1)
	if r.poolPages > 0 {
		pages := r.poolPages - metalKVPages(len(groups[1]))
		if pages < 1 {
			return 0, errMetalKVPoolExhausted
		}
		if pages < metalKVPages(position+1) {
			position = pages*metalKVPageTokens - 1
		}
	}
	if err := r.positioner.AdvanceUncomputed(active, position); err != nil {
		return 0, err
	}
	seqs := []gpudecode.BatchSequence{active, prompt}
	started := r.now()
	if mixed != nil && mixed.canMix(1, 1+len(groups[1])) {
		_, _, err := mixed.mixedStep(seqs, groups, 1, true)
		return r.now().Sub(started), err
	}
	if err := cacheBatchPrompts(prefill, seqs[1:], groups[1:]); err != nil {
		return 0, err
	}
	_, err := r.dec.Decode(seqs[:1], groups[0])
	return r.now().Sub(started), err
}
