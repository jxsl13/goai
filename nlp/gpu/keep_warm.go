package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Reading the weights every 500 ms kept the mappings alive in #2431.
const keepWarmInterval = 500 * time.Millisecond

type warmDecoder interface{ touchWeights() error }

// waitForWork blocks until a request may be runnable. It returns false when
// the scheduler closes.
func (s *BatchScheduler) waitForWork(lastStep time.Time) bool {
	var tick <-chan time.Time
	warm, _ := s.dec.(warmDecoder)
	if s.cfg.KeepWarm != nil && warm != nil {
		ticker := time.NewTicker(keepWarmInterval)
		defer ticker.Stop()
		tick = ticker.C
	}
	for {
		select {
		case <-s.stop:
			return false
		case <-s.wake:
			return true
		case <-tick:
			if !s.cfg.KeepWarm(time.Since(lastStep)) || warm.touchWeights() != nil {
				tick = nil
			} else if s.draft != nil {
				if draft, ok := s.draft.Decoder.(warmDecoder); ok {
					_ = draft.touchWeights() // the draft only speeds up decoding
				}
			}
		}
	}
}

// touchWeights reads one byte of every weight and buffer on the GPU.
func (d *Decoder) touchWeights(extra ...gpudecode.Buffer) error {
	if d.ops.touchResources == nil {
		return nil
	}
	weights := d.qweights
	if d.headScreen != nil {
		weights = append(weights[:len(weights):len(weights)], d.headScreen)
	}
	return d.ops.touchResources(append(extra, d.all...), weights)
}

func (d *singleDecoder) touchWeights() error { return d.dec.touchWeights() }

func (b *batchedMetalDecoder) touchWeights() error {
	var pages []gpudecode.Buffer
	if b.paged != nil {
		for _, slab := range b.paged.slabs {
			pages = append(pages, slab...)
		}
	}
	return b.model.touchWeights(pages...)
}
