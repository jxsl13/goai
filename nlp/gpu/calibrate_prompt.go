package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (r calibrationRun) prompts(cal *Calibration, prefill gpudecode.BatchedLlamaPrefiller, capacity, contextLimit int, decodeStep time.Duration) error {
	mixed, _ := r.dec.(mixedBatchDecoder)
	estimate := 12 * min(decodeStep, r.deadline.Sub(r.now())/12)
	for _, rows := range [...]int{256, 512, 1024} {
		if rows > contextLimit || !r.hasTime(estimate) {
			break
		}
		tokens := make([]int32, rows)
		for i := range tokens {
			tokens[i] = r.token
		}
		groups := [][]int32{{r.token}, tokens}
		prefillStep, err := r.median(estimate, func() (time.Duration, error) {
			return r.promptSample(prefill, mixed, groups, false)
		})
		if err != nil {
			return err
		}
		if prefillStep == 0 {
			break
		}
		timing := PromptTiming{Rows: rows, Prefill: prefillStep}
		if capacity > 1 {
			timing.Mixed, err = r.median(prefillStep+decodeStep, func() (time.Duration, error) {
				return r.promptSample(prefill, mixed, groups, true)
			})
			if err != nil {
				return err
			}
			if timing.Mixed > 0 {
				timing.Active = 1
			}
		}
		cal.Prompt = append(cal.Prompt, timing)
		estimate = 2 * prefillStep
	}
	return nil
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
	if err := r.positioner.AdvanceUncomputed(active, min(512, r.dec.Ctx()-1)); err != nil {
		return 0, err
	}
	seqs := []gpudecode.BatchSequence{active, prompt}
	started := r.now()
	if mixed != nil && 1+len(groups[1]) <= mixed.mixedBatchLimit() {
		_, _, err := mixed.mixedStep(seqs, groups, 1, true)
		return r.now().Sub(started), err
	}
	if err := cacheBatchPrompts(prefill, seqs[1:], groups[1:]); err != nil {
		return 0, err
	}
	_, err := r.dec.Decode(seqs[:1], groups[0])
	return r.now().Sub(started), err
}
