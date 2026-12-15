package gpu

import (
	"fmt"
	"slices"
)

// Keep the checkpoint page-aligned so restoration never has to append
// into the middle of a published or shared page.
func (r *scheduledBatchRequest) shiftBoundary(ctxSize int) int {
	if r.deferredTokens == 0 || r.mtp {
		return 0
	}
	keep := min(r.shift.Keep, ctxSize-4)
	return keep - keep%sharedPromptBlock
}

// shiftContexts shifts every running request whose next token would not
// fit its context, as llama-server does before a decode.
func (s *BatchScheduler) shiftContexts(running []*scheduledBatchRequest) []*scheduledBatchRequest {
	for i := 0; i < len(running); i++ {
		r := running[i]
		if r.shift == nil || r.seq == nil || r.pos+1 != len(r.history) || len(r.history) < s.ctxSize {
			continue
		}
		if err := s.shiftContext(r); err != nil {
			r.finish(err)
			running = slices.Delete(running, i, i+1)
			i--
		}
	}
	return running
}

// shiftContext keeps the unchanged prefix where possible. Tokens after
// the gap must be recomputed at their new positions.
func (s *BatchScheduler) shiftContext(r *scheduledBatchRequest) error {
	// llama-server counts the tokens in its cache: every token but the one
	// about to be decoded.
	cached := len(r.history) - 1
	keep := min(r.shift.Keep, s.ctxSize-4)
	left := cached - keep
	discard := r.shift.Discard
	if discard == 0 {
		discard = left / 2
	}
	discard = min(max(discard, 0), max(0, left-1))
	if keep < 0 || discard == 0 {
		return fmt.Errorf("nlp/gpu: the context is full and the shift would drop no tokens (keep %d)", keep)
	}
	r.history = slices.Delete(r.history, keep, keep+discard)
	available := min(discard, r.deferredTokens)
	r.end -= discard - available
	r.deferredTokens -= available
	// Prompt tokens among the dropped ones no longer count as prompt.
	r.promptLen -= max(0, min(r.promptLen, keep+discard)-keep)
	r.promptLen = max(r.promptLen, 0)
	// A draft or a pending lookup prediction still describes the old
	// history. Truncating the tail cannot remove a gap in its middle.
	if r.draftSeq != nil {
		r.draftSeq.Release()
		r.draftSeq = nil
		r.draftLen = 0
	}
	if r.lookup != nil {
		*r.lookup = promptLookupGate{}
	}
	r.preempted, r.promptRemembered = true, false
	r.pos = 0
	if seq, ok := r.seq.(interface{ retainPrefix(int) int }); ok && keep > 0 {
		r.pos = seq.retainPrefix(keep)
	}
	if r.pos == 0 {
		r.seq.Release()
		r.seq = s.reserve(r)
		if r.seq == nil {
			return fmt.Errorf("nlp/gpu: batch scheduler could not reserve a slot to shift the context")
		}
	}
	r.stream.shifts.Add(1)
	return nil
}
