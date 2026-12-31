package gpu

import "slices"

const admissionWindow = 16
const maxAdmissionBypasses = 8

type queuePrefixEstimator interface {
	queueSlots() int
	queuePrefix(*scheduledBatchRequest) int
}

func (b *batchedMetalDecoder) queueSlots() int { return len(b.slots) }

func (b *batchedMetalDecoder) queuePrefix(r *scheduledBatchRequest) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.model == nil || b.prefixes == nil || !r.reusePrompt {
		return 0
	}
	key := b.loraKeyFor(r.lora)
	limit := len(r.history) - 1
	prefix := r.history[:limit]
	shared := 0
	var boundary *metalCachedPage
	p := b.paged
	if p != nil {
		// matchPrefix and matchesParked share path scratch. An estimate must
		// not replace the path left by the last real reservation.
		p.matched, p.queueMatch = p.queueMatch[:0], p.matched
		defer func() { p.matched, p.queueMatch = p.queueMatch, p.matched }()
	}
	if p != nil && !b.slotOnly && !r.mtp {
		pages, last := p.matchPrefix(prefix, b.model.qwen35 != nil, key)
		boundary = last
		shared = len(pages) * metalKVPageTokens
	}
	choice := b.selectPrefixSlot(r.history, limit, r.mtp, key, shared)
	length := choice.length
	if choice.slot >= 0 && p != nil && b.model.qwen35 != nil && !r.mtp && !b.slotOnly && length < limit && (len(p.free) > 0 || p.idle.Len() > 0) {
		length, _, _ = b.recurrentPromptSource(prefix, key, length)
	}
	if choice.slot >= 0 && p != nil && (p.tailRows != 0 || len(p.byStart) != 0) && b.model.qwen35 == nil && !r.mtp && !b.slotOnly && length < limit {
		var parent metalKVHash
		if boundary != nil {
			parent = boundary.key
		} else {
			parent = p.rootFor(key)
		}
		if rows, entry := p.matchDisplacedTail(parent, prefix[shared:], length-shared); entry != nil {
			length = shared + rows
		}
	}
	return length
}

func (d *singleDecoder) queueSlots() int { return 1 }

func (d *singleDecoder) queuePrefix(r *scheduledBatchRequest) int {
	if d.seq != nil || !d.reusable || !r.reusePrompt {
		return 0
	}
	n, _, restore := d.singlePrefixMatch(r.history, !r.preempted && (r.shift == nil || len(r.history) < d.Ctx()))
	if restore && len(d.periodic) == 0 && d.branchState == nil && d.mixerState == nil && (d.checkpoint == nil || d.checkpoint.owner != d.dec) {
		return 0
	}
	return n
}

// The scheduler alone removes waiting entries. Submit may append while
// admission checks run outside the queue lock.
func (s *BatchScheduler) selectAdmission(step *batchIteration, running []*scheduledBatchRequest, state AdmissionState, waiting []*scheduledBatchRequest) int {
	window := waiting[:min(len(waiting), admissionWindow)]
	deniedLength := 0
	fits := func(r *scheduledBatchRequest) bool {
		if len(running) == 0 {
			return true
		}
		n := len(r.history)
		if s.cfg.Admit != nil {
			if n == deniedLength {
				return false
			}
			state.CandidatePrompt = n
			if !s.cfg.Admit(state) {
				deniedLength = n
				return false
			}
		}
		return step.admitKV(s.dec, running, r)
	}
	head := window[0]
	headFits := fits(head)
	estimator, _ := s.dec.(queuePrefixEstimator)
	rank := window[0].waitedForAdmission
	if estimator != nil {
		rank = rank || len(waiting)+len(running) > min(s.cfg.TokenBudget, estimator.queueSlots())
	}
	if len(window) == 1 || head.bypasses >= maxAdmissionBypasses || headFits && !rank || estimator != nil && len(running) >= estimator.queueSlots() {
		if headFits {
			return 0
		}
		return -1
	}
	// The callback sees only the prompt length for a given running set.
	// A queue of equally sized requests cannot bypass its policy rejection.
	if deniedLength != 0 {
		different := false
		for _, r := range window[1:] {
			if len(r.history) != deniedLength {
				different = true
				break
			}
		}
		if !different {
			return -1
		}
	}
	var cached [admissionWindow]int
	matched := false
	for i, r := range window {
		if estimator != nil && r.reusePrompt && r.ctx.Err() == nil {
			cached[i] = estimator.queuePrefix(r)
			matched = matched || cached[i] > 0
		}
		if r.bypasses >= maxAdmissionBypasses {
			window = window[:i+1]
			break
		}
	}
	best := -1
	for i, r := range window {
		if r.ctx.Err() != nil {
			continue
		}
		if best >= 0 && !preferAdmission(r, window[best], cached[i], cached[best], matched, step.metrics.PrefillTokens+step.metrics.Generated) {
			continue
		}
		if i == 0 && headFits || i > 0 && fits(r) {
			best = i
		}
	}
	return best
}

func preferAdmission(a, b *scheduledBatchRequest, hitA, hitB int, matched bool, work uint64) bool {
	if a.priority != b.priority {
		return a.priority > b.priority
	}
	if !matched {
		return false
	}
	// One token of initial credit ranks simultaneous arrivals by uncached
	// work. Later, measured prefill and generated tokens age each request.
	ratio := func(r *scheduledBatchRequest, cached int) float64 {
		waited := work - min(work, r.queuedAtWork)
		return (1 + float64(waited)) / float64(max(1, len(r.history)-cached))
	}
	ar, br := ratio(a, hitA), ratio(b, hitB)
	if ar != br {
		return ar > br
	}
	reply := func(r *scheduledBatchRequest) int {
		limit := r.end - len(r.history) + r.deferredTokens
		if r.expectedReply > 0 {
			return min(limit, r.expectedReply)
		}
		return limit
	}
	return reply(a) < reply(b)
}

func (s *BatchScheduler) removeWaiting(index int, admitted bool) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if admitted {
		for _, r := range s.waiting[:index] {
			r.bypasses++
		}
	}
	s.waiting = slices.Delete(s.waiting, index, index+1)
}

// A preempted request begins a new waiting interval when it loses its slot.
func (s *BatchScheduler) enqueueLocked(r *scheduledBatchRequest) {
	r.queuedAtWork = s.metrics.PrefillTokens + s.metrics.Generated
	r.bypasses = 0
	r.waitedForAdmission = false
	s.waiting = append(s.waiting, r)
}
