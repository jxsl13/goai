package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (r calibrationRun) weightCache(cal *Calibration, decoder gpudecode.BatchedLlamaPrefiller, budget int64) error {
	if budget == 0 || len(cal.Prompt) == 0 || cal.Prompt[0].Prefill <= 0 {
		return nil
	}
	batch, ok := decoder.(*batchedMetalDecoder)
	if !ok {
		return nil
	}
	factory, err := metalFactory()
	if err != nil {
		return err
	}
	memory, ok := factory.(interface{ DecodeWeightCacheMemory() (used, limit int64) })
	if !ok {
		return nil
	}
	used, limit := memory.DecodeWeightCacheMemory()
	if available := limit - used; available <= 0 || available > budget {
		return nil
	}
	timing := cal.Prompt[0]
	// The standalone prompt grid already ran this exact input with
	// three warmups and nine timed iterations. Only repeat the baseline
	// when the supplied decoder had caching enabled during that grid.
	samples := calibrationSteps + calibrationSteps/2
	if batch.cacheWeights {
		samples *= 2
	}
	if !r.hasSamples(timing.Prefill, samples) {
		return nil
	}
	groups := [][]int32{{r.tokens[0]}, r.sampleTokens(timing.Rows)}
	ops := &batch.model.ops
	plain, decode := ops.newRecorder, ops.newDecodeRecorder
	defer func() {
		ops.newRecorder, ops.newDecodeRecorder = plain, decode
	}()
	duration := [2]time.Duration{timing.Prefill, 0}
	before := used
	for arm, enable := range [...]bool{false, true} {
		if !enable && !batch.cacheWeights {
			continue
		}
		ops.newRecorder = cacheProbeRecorder(plain, enable)
		ops.newDecodeRecorder = cacheProbeRecorder(decode, enable)
		duration[arm], err = r.median(timing.Prefill, func() (time.Duration, error) {
			return r.promptSample(decoder, nil, groups, false)
		})
		if err != nil || duration[arm] == 0 {
			return err
		}
		if !enable {
			before, _ = memory.DecodeWeightCacheMemory()
		}
	}
	used, _ = memory.DecodeWeightCacheMemory()
	if bytes := used - before; bytes > 0 && bytes <= budget {
		cal.WeightCache = &WeightCacheTiming{Bytes: bytes, Uncached: duration[0], Cached: duration[1]}
	}
	return nil
}

func cacheProbeRecorder(acquire func() (recorder, error), enabled bool) func() (recorder, error) {
	if acquire == nil {
		return nil
	}
	return func() (recorder, error) {
		r, err := acquire()
		if err != nil {
			return nil, err
		}
		if cache, ok := r.(interface{ SetBatchWeightCache(bool) }); ok {
			cache.SetBatchWeightCache(enabled)
		}
		return r, nil
	}
}
