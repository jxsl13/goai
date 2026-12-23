package gpu

import (
	"context"
	"time"
)

// A request that arrives during a background step waits for its end, so steps
// start small and grow while they stay short.
const (
	backgroundStartRows = 32
	backgroundStepTime  = 100 * time.Millisecond
)

// Prefill evaluates req.Prompt while no request runs or waits, so that a later
// request starting with the same tokens finds them in the prompt cache. It
// generates nothing. The last prompt token stays unevaluated. A request that
// arrives waits for at most one step, for which the scheduler aims at 100 ms,
// and continues from the tokens evaluated so far. A prompt that has not
// started yet is dropped when a request or another Prefill follows.
//
// Pass the options of the expected request, because LoRA scales and the
// eligibility for speculation select the cache. Prefill does nothing for a
// request with media or one that does not reuse prompts.
func (s *BatchScheduler) Prefill(req BatchRequest) error {
	reuse := s.cfg.ReusePrompt
	if req.CachePrompt != nil {
		reuse = *req.CachePrompt
	}
	if !reuse || len(req.Media) != 0 || len(req.Prompt) < 2 || len(req.Prompt) >= s.ctxSize {
		return nil
	}
	req.MaxNew, req.ContextShift, req.LookupText = 2, nil, nil
	_, err := s.submit(context.Background(), req, true)
	return err
}

func (r *scheduledBatchRequest) backgroundDone() bool { return r.pos >= len(r.history)-1 }

// pauseBackground ends a background prompt that is complete or in the way of a
// request, and keeps what it evaluated.
func (s *BatchScheduler) pauseBackground(running []*scheduledBatchRequest) []*scheduledBatchRequest {
	if len(running) != 1 || !running[0].background {
		return running
	}
	r := running[0]
	s.mu.Lock()
	idle := len(s.waiting) == 0 && s.background == nil
	s.mu.Unlock()
	if idle && !r.backgroundDone() {
		return running
	}
	if seq, ok := r.seq.(promptBatchSequence); ok && r.backgroundDone() {
		seq.RememberPrompt(r.history[:r.pos])
	}
	r.promptRemembered = true // finish keeps the live state at r.pos
	r.finish(nil)
	return running[:0]
}

func (s *BatchScheduler) startBackground(step *batchIteration, running []*scheduledBatchRequest) []*scheduledBatchRequest {
	s.mu.Lock()
	r := s.background
	if r == nil || len(running) != 0 || len(s.waiting) != 0 {
		s.mu.Unlock()
		return running
	}
	s.background = nil
	s.mu.Unlock()
	if step.mtpGates[1].paused {
		r.mtp = false // the next request will not draft either
	}
	if !step.admitKV(s.dec, nil, r) {
		r.finish(nil)
		return running
	}
	step.lastRow = metalReplayRow{}
	if r.seq = s.reserve(r); r.seq == nil {
		r.finish(nil)
		return running
	}
	s.backgroundRows = backgroundStartRows
	return s.pauseBackground(append(running, r))
}

func (s *BatchScheduler) resizeBackground(elapsed time.Duration, rows int) {
	switch {
	case elapsed > backgroundStepTime:
		s.backgroundRows = max(backgroundStartRows, rows/2)
	case elapsed < backgroundStepTime/2:
		s.backgroundRows = min(s.cfg.PrefillBatch, 2*rows)
	}
}
