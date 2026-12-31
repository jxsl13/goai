package gpu

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

func withBatchResources(dec gpudecode.BatchedLlama, run func() error) error {
	if scoped, ok := dec.(interface{ withBatchResources(func() error) error }); ok {
		return scoped.withBatchResources(run)
	}
	return run()
}

type pagedKVReservation struct {
	seq    gpudecode.BatchSequence
	tokens int
	prefix []int // eligible for a live fork, excluding the token used for sampling
}

type pagedKVAdmitter interface {
	canAdmitKV(running []pagedKVReservation, prompt []int, reuse bool, scales []float32) bool
}

type mixedBatchDecoder interface {
	mixedPromptRows(decodeRows, limit, pending int) int
	canMix(decodeRows, total int) bool
	mixedStep(active []gpudecode.BatchSequence, tokens [][]int32, decodeRows int, greedy bool) ([]int32, gpudecode.BatchLogits, error)
}

type promptBatchDecoder interface {
	NewSequenceForPrompt([]int) gpudecode.BatchSequence
}

type promptBatchSequence interface {
	RememberPrompt([]int)
	RememberConsumed([]int)
}

func (s *BatchScheduler) reserve(r *scheduledBatchRequest) gpudecode.BatchSequence {
	var seq gpudecode.BatchSequence
	if r.lora != nil {
		seq = reserveLoRA(s.dec, r)
	} else if r.mtp {
		var prompt []int
		if r.reusePrompt {
			prompt = r.history
		}
		seq = s.dec.(mtpBatchDecoder).newSequenceForMTP(prompt)
	} else if single, ok := s.dec.(*singleDecoder); ok && r.reusePrompt {
		seq = single.newPromptSequence(r.history, !r.preempted && !r.background && (r.shift == nil || len(r.history) < s.ctxSize))
	} else if cached, ok := s.dec.(promptBatchDecoder); ok && r.reusePrompt {
		seq = cached.NewSequenceForPrompt(r.history)
	} else {
		seq = s.dec.NewSequence()
	}
	if seq != nil {
		s.configureSequence(r, seq)
	}
	return seq
}

func (s *BatchScheduler) configureSequence(r *scheduledBatchRequest, seq gpudecode.BatchSequence) {
	if limited, ok := seq.(interface{ setPromptLimits(*BatchSchedulerConfig) }); ok {
		limited.setPromptLimits(&s.cfg)
	}
	if media, ok := seq.(mediaBatchSequence); ok && len(r.media) != 0 {
		media.setMedia(r.media)
	}
	r.pos = seq.Len()
	if r.reusePrompt && !r.preempted && !r.mtp && r.pos > 0 && r.pos+1 < r.promptLen {
		if m, ok := seq.(*metalBatchSequence); ok {
			m.rememberLivePrefix(r.history[:r.pos])
		}
	}
	if !r.preempted {
		r.stream.cached.Store(int64(r.pos))
	}
	if one, ok := seq.(*singleSequence); ok && one.residentFinal {
		d := one.owner.dec
		r.resident = &metalBatchLogits{buf: d.logits.b, rows: 1, cols: d.v}
		one.residentFinal = false
	}
	if r.resident != nil {
		// emit consumes the sampling row. Its KV is already at seq.Len().
		r.pos--
	}
}

type batchIteration struct {
	shortPass         bool                   // short prompts reach their sampling rows together on the next step
	ahead             *scheduledBatchRequest // its next step is already submitted
	alone             bool                   // one request is running and none waits
	plainSteps        int                    // since prompt lookup last had something to propose
	lastRow           metalReplayRow
	deferPrompts      bool
	targetStep        time.Duration
	stepCredit        time.Duration // time saved against targetStep, see payStep
	mixed             mixedBatchDecoder
	ready, prefill    []*scheduledBatchRequest
	sampleBatch       bool // every prompt in this pass includes its sampling row
	seqs              []gpudecode.BatchSequence
	groups            [][]int32
	tokens            []int32
	host              []float32
	samplerLogits     []float64
	guides            []deviceGuidedSampler
	masks             [][]uint32
	maskWords         []uint32
	maskedIDs         []int32
	scoreCounts       []int32
	scoreIDs          []int32
	scoreValues       []float32
	scoreStride       int
	sampleDraws       []gpudecode.MaskedSampleDraw
	sampleResults     []gpudecode.MaskedSampleResult
	sampleSamplers    []*nlp.Sampler
	hostRows          []int
	samplingRows      []batchSamplingRow
	patches           []gpudecode.LogitPatch
	patchOffsets      []uint32
	patchValues       []float32
	patchCounts       []int32
	patchEnds         []int
	historyCounts     map[int]int32
	penaltyCounts     []int32
	patchIDs          []int
	metrics           BatchMetrics
	decodeEWMA        time.Duration
	kvReservations    []pagedKVReservation
	pressureAt        int
	kvPausedSince     time.Time // first refused step of a lone request, or zero
	observeDecode     func(DecodeTiming)
	draft             *DraftModel
	draftWindow       [servingDraftTokens + 1]int
	draftPrompt       []int32
	nextPrefill       int
	finishMTP         *scheduledBatchRequest
	lastMTPFirst      time.Time // last time an MTP stream delivered its first token
	tokenBudget       int
	lookupWindows     [][]int
	pickHistory       []int // history of the window that is being sampled
	plainLengths      []int
	nextLookup        int
	prefillEnd        []int
	prefillWait       []bool
	prefixCandidates  []scheduledPrefixFork
	prefixOrder       []int
	prefixShared      []int
	mtpForkRows       int
	admitLimit        int                              // active streams at the last refused admission, or zero
	mtpGates          [batchedLookupSaturation]mtpGate // by active streams
	checkpointSpacing int
	checkpointLimit   int
	checkpointSlots   int
	prefixForks       []promptPrefixFork
	saveShared        bool      // save a checkpoint inside a short system prompt
	mergeRows         int       // most prompt rows in a pass with merged experts
	sharedPage        bool      // the previous burst copied a full prompt page
	lastShared        time.Time // last step with several requests
	mergeChunk        int       // chunk size of the current merged pass, or zero
}

func (s *BatchScheduler) run() {
	var running []*scheduledBatchRequest
	defer func() {
		for _, r := range running {
			r.finish(ErrBatchSchedulerClosed)
		}
		s.mu.Lock()
		for _, r := range s.waiting {
			r.finish(ErrBatchSchedulerClosed)
		}
		s.waiting = nil
		if s.background != nil {
			s.background.finish(nil)
			s.background = nil
		}
		s.metrics.Running, s.metrics.KVTokens = 0, 0
		s.mu.Unlock()
		if !s.borrowed {
			s.dec.Close()
			if s.draft != nil {
				s.draft.Decoder.Close()
			}
		}
		close(s.done)
	}()
	step := &batchIteration{
		observeDecode: s.cfg.ObserveDecode, draft: s.draft,
		deferPrompts: s.cfg.DisableContinuousBatching, targetStep: s.cfg.TargetStep,
		mergeRows: s.cfg.MergedPrefill,
	}
	step.stepCredit = step.creditLimit()
	if s.mtpSlots > 1 {
		step.mtpForkRows = min(s.cfg.PrefillBatch, s.cfg.TokenBudget)
	}
	prefiller, _ := s.dec.(gpudecode.BatchedLlamaPrefiller)
	packing, _ := s.dec.(interface{ spreadsPrefill() bool })
	spreadPrefill := packing != nil && packing.spreadsPrefill()
	var concurrentPrefix concurrentPromptDecoder
	if prefiller != nil {
		concurrentPrefix, _ = s.dec.(concurrentPromptDecoder)
		if concurrentPrefix != nil && concurrentPrefix.promptForkNeedsLiveState() {
			step.checkpointSpacing = s.cfg.CheckpointInterval
			step.checkpointLimit = s.cfg.MaxCheckpoints
			if budget, ok := s.dec.(interface{ promptCheckpointCapacity(int64) int }); ok {
				step.checkpointSlots = budget.promptCheckpointCapacity(s.cfg.PromptCacheBytes)
				if step.checkpointSlots == 0 {
					step.checkpointLimit = -1
				}
			}
		}
	}
	lookAhead := step.checkpointSlots >= 2 && (step.checkpointLimit == 0 || step.checkpointLimit >= 2) &&
		concurrentPrefix.canForkPromptTail()
	step.mixed, _ = s.dec.(mixedBatchDecoder)
	lastStep := time.Now()
	for {
		select {
		case <-s.stop:
			return
		default:
		}
		running = slices.DeleteFunc(running, func(r *scheduledBatchRequest) bool {
			if err := r.ctx.Err(); err != nil {
				r.finish(err)
				return true
			}
			return false
		})
		running = s.pauseBackground(running)
		running = s.admit(step, running)
		running = s.startBackground(step, running)
		running = s.shiftContexts(running)
		if err := step.sharePromptPrefixes(concurrentPrefix, running); err != nil {
			for _, r := range running {
				r.finish(err)
			}
			running = running[:0]
			continue
		}
		if lookAhead {
			s.planQueuedPrefix(running)
		}
		s.publish(step, running)
		mode := s.cfg.Speculative
		switch {
		case mode == SpeculativeAuto && s.lookup && len(running) >= s.cfg.LookupLimit:
			mode = pauseLookupUnderLoad(running)
		case mode == SpeculativeMTP && len(running) >= batchedLookupSaturation:
			mode = pauseMTP(running)
		}
		step.alone = len(running) == 1 && !s.hasWaiting()
		budget, prefillBatch := s.cfg.TokenBudget, s.cfg.PrefillBatch
		if len(running) == 1 && s.cfg.SoloPrefillBatch > 0 {
			prefillBatch = min(prefillBatch, s.cfg.SoloPrefillBatch)
		}
		background := len(running) == 1 && running[0].background
		if background {
			prefillBatch = min(prefillBatch, s.backgroundRows)
		}
		step.build(running, budget, prefillBatch, s.cfg.PrefillChunk, prefiller != nil, spreadPrefill, s.ctxSize)
		if len(step.ready)+len(step.prefill) == 0 {
			if !s.waitForWork(lastStep) {
				return
			}
			continue
		}
		var started time.Time
		if (s.cfg.Admit != nil || s.cfg.TargetStep > 0) && len(step.ready) > 0 && step.residentPrompt() == nil {
			started = time.Now()
		}
		stepStart := time.Now()
		err := withBatchResources(s.dec, func() error {
			return step.execute(s.dec, prefiller, len(running) == 1, mode)
		})
		if background {
			s.resizeBackground(time.Since(stepStart), prefillBatch)
		}
		lastStep = time.Now()
		if err != nil {
			if errors.Is(err, errMetalKVPoolExhausted) && len(running) > 1 {
				running = s.yieldKVSlot(running)
				step.pressureAt = len(running)
				continue
			}
			if errors.Is(err, errMetalKVGrowthPaused) && !background && s.waitForKVGrowth(step, running[0]) {
				continue
			}
			step.kvPausedSince = time.Time{}
			for _, r := range running {
				r.finish(err)
			}
			running = running[:0]
			continue
		}
		step.kvPausedSince = time.Time{}
		if !started.IsZero() {
			// Zero marks an unmeasured EWMA, so a step faster than the
			// clock's resolution (coarse on Windows) still counts as 1ns.
			elapsed := max(time.Since(started), time.Nanosecond)
			if step.decodeEWMA == 0 {
				step.decodeEWMA = elapsed
			} else {
				step.decodeEWMA += (elapsed - step.decodeEWMA) / 8
			}
			step.payStep(elapsed)
		}
		running = slices.DeleteFunc(running, func(r *scheduledBatchRequest) bool { return r.seq == nil })
		s.publish(step, running)
	}
}

// creditLimit lets about a hundred steps run a fifth over the target before
// prompts have to wait, so a short burst of prompts is read without pauses.
func (b *batchIteration) creditLimit() time.Duration {
	return 20 * min(b.targetStep, math.MaxInt64/20)
}

// payStep books a finished decode step against the target. Fast steps earn
// credit for later prompt rows.
func (b *batchIteration) payStep(elapsed time.Duration) {
	limit := b.creditLimit()
	b.stepCredit = max(-limit, min(limit, b.stepCredit+b.targetStep-elapsed))
}

func (s *BatchScheduler) publish(step *batchIteration, running []*scheduledBatchRequest) {
	step.metrics.Running = len(running)
	step.metrics.KVTokens = 0
	for _, r := range running {
		if r.background {
			step.metrics.Running--
			continue
		}
		step.metrics.KVTokens += r.pos
	}
	s.mu.Lock()
	s.metrics = step.metrics
	s.mu.Unlock()
}

const denseBurstRows = 256

// Estimate the batch from the first arrival, then check every remaining
// prompt length before scoring. The wider pass is verified on Qwen3.5 2B.
func (d *batchedMetalDecoder) densePeerLimits(count, longest int) (peers, rows int) {
	if d.sampleRowLimit == 64 {
		if d.model.d == 2048 && count > 8 && longest <= 16 {
			return 16, denseBurstRows
		}
		return 16, 112
	}
	return 8, d.sampleRowLimit
}

// densePromptLimit bounds collection when sampling runs separately.
// The 2560-wide Q4_K model changed a greedy token in longer groups.
func (d *batchedMetalDecoder) densePromptLimit() int {
	if d.mlx4PromptPeers || d.model.d == 2048 || d.model.d == 4096 {
		return metalBatchTile / 4
	}
	return d.sampleRowLimit
}

// Short text prompts may fit the same pass before or after a cache hit.
func (r *scheduledBatchRequest) batchPrompt() bool {
	return r.promptLen-r.pos >= 2 && !r.preempted && !r.mtp && !r.drafts &&
		!r.background && r.lora == nil && r.deferredTokens == 0 && len(r.media) == 0
}

// The mapped Qwen3 gate sets shortPrefillTile on M2 Pro. Keep
// simultaneous scoring within the measured 16 by 12 prompt grid.
const (
	qwen3PeerLimit = 16
	qwen3PeerRows  = 8
	qwen3ColdRows  = 12
)

// Longer suffixes after a cached prefix changed greedy tokens in
// independent replay on both Qwen3 models. Only widen fresh prompts.
func qwen3PromptLimit(cached int) int {
	if cached == 0 {
		return qwen3ColdRows
	}
	return qwen3PeerRows
}

func (d *batchedMetalDecoder) qwen3PromptPeers() bool {
	return d.model != nil && d.model.qwen35 == nil && d.shortPrefillTile == 64 &&
		d.paged != nil && !d.paged.layout.q8 && (d.model.d == 2560 || d.model.d == 4096)
}

// Compare at most seven waiting requests through the first page
// beyond the estimated hit. A cached header alone saves no new work.
func sharedOpening(waiting []*scheduledBatchRequest, cached int) bool {
	end := cached + sharedPromptBlock
	eligible := func(r *scheduledBatchRequest) bool {
		return r.reusePrompt && r.batchPrompt() && len(r.history) > end
	}
	for i, r := range waiting {
		if !eligible(r) {
			continue
		}
		for _, peer := range waiting[:i] {
			if eligible(peer) && slices.Equal(peer.history[:end], r.history[:end]) {
				return true
			}
		}
	}
	return false
}

// waitForPromptPeers lets simultaneous prompts share weight reads.
// Called with s.mu held only when idle. All deadlines start at the first submission.
func (s *BatchScheduler) waitForPromptPeers(lastShared time.Time, sharedPage bool) {
	d, ok := s.dec.(*batchedMetalDecoder)
	if !ok || d.model == nil || len(d.slots) < 2 || len(s.waiting) >= len(d.slots) {
		return
	}
	first := s.waiting[0]
	target := len(d.slots)
	window := 500 * time.Microsecond
	extendAt := 2
	shortQwen := d.qwen3PromptPeers()
	// Bound comparisons under the queue lock to one prefill tile.
	// The outstanding work needs a page, eight rows and a sample.
	const minPagePrompt = sharedPromptBlock + 8 + 1
	pageBurst := d.firstPageRows != 0 && first.reusePrompt &&
		first.promptLen >= minPagePrompt && first.promptLen <= metalBatchTile
	collectPages := false
	cachedRows := 0
	if d.model.denseQwen35() && d.sampleRowLimit > 0 {
		if first.pos != 0 || !first.batchPrompt() {
			return
		}
		peers, rows := d.densePeerLimits(target, first.promptLen)
		budget := min(s.cfg.TokenBudget, s.cfg.PrefillBatch)
		// Two passes can spread independent prefixes across all streams
		// before decoding starts. Require two full pages per prefix.
		// Shorter groups changed a greedy continuation at 40 tokens.
		twoPass := s.cfg.PreferPrefillThroughput && d.mlx4PromptPeers && target >= 8 &&
			budget == metalBatchTile && first.promptLen > 2*metalKVPageTokens && first.promptLen <= d.densePromptLimit()
		quiet := len(s.waiting) == 1 && time.Since(lastShared) >= time.Second
		if quiet && !twoPass {
			return
		}
		target = min(target, peers, budget/first.promptLen)
		// Keep joint scoring separate from collection. A long prompt
		// can share prefill even when its final row is scored later.
		mappedQ4 := d.shortPrefillTile == 64 && d.sampleRowLimit == 64
		limit := metalBatchTile / peers
		// Fit at least four equal prompts in one prefill pass. The
		// scoring limit does not apply to a separately sampled prefix.
		longer := (mappedQ4 || d.mlx4PromptPeers) && target >= 4 &&
			first.promptLen > limit && first.promptLen <= d.densePromptLimit()
		if longer && first.reusePrompt && (twoPass || len(s.waiting) < target) {
			// Estimate only the work that remains after restoring state.
			// As in admission, let submitters append during the lookup.
			s.mu.Unlock()
			cached := d.queuePrefix(first)
			s.mu.Lock()
			twoPass = twoPass && cached == 0
			if quiet && !twoPass {
				return
			}
			longer = first.promptLen-cached > limit
		}
		if longer {
			// A pair can start after the initial window. Only extend
			// the deadline once a third request confirms a larger burst.
			extendAt = 3
		}
		if longer || d.mlx4PromptPeers && target > 8 && first.promptLen <= limit {
			rows = metalBatchTile
		} else if target > 8 && mappedQ4 && first.promptLen <= rows/9 {
			rows = denseBurstRows
		}
		if twoPass {
			// Each prefix leaves one input row for sampling.
			target = min(len(d.slots), peers, 2*budget/(first.promptLen-1))
		} else {
			target = min(target, rows/first.promptLen)
		}
		if rows == metalBatchTile || target > 8 && (first.promptLen <= 9 || rows == denseBurstRows) {
			window = 3 * time.Millisecond
		}
		// A long prompt can fill the pass by itself. Wait briefly
		// for shorter peers only if the previous group had one.
		if s.sawShortPrompt && budget == metalBatchTile && first.promptLen >= longBurstPrompt && first.promptLen <= 2*metalBatchTile &&
			first.end > first.promptLen && first.end-first.promptLen <= 8 && d.firstResponseLimit() > 0 &&
			!s.cfg.DisableContinuousBatching && len(s.waiting) < 4 {
			if first.reusePrompt {
				s.mu.Unlock()
				cached := d.queuePrefix(first)
				s.mu.Lock()
				if cached > 0 {
					return
				}
			}
			target = min(4, len(d.slots))
		}
	} else if shortQwen || pageBurst {
		if first.pos != 0 || !first.batchPrompt() ||
			len(s.waiting) == 1 && time.Since(lastShared) >= time.Second {
			return
		}
		target = min(target, qwen3PeerLimit)
		if len(s.waiting) >= target {
			return
		}
		budget := min(s.cfg.TokenBudget, s.cfg.PrefillBatch)
		rows := first.promptLen
		// Estimate reuse only when it can affect the decision. An
		// exact hit still needs its last row for fresh logits.
		if first.reusePrompt && (rows > qwen3PeerRows || rows > budget/target) {
			s.mu.Unlock()
			rows -= d.queuePrefix(first)
			s.mu.Lock()
		}
		if !shortQwen || rows > qwen3PromptLimit(first.promptLen-rows) {
			if !pageBurst || rows < minPagePrompt || rows > 128 || budget < 2*rows {
				return
			}
			// Confirm a shared page beyond the restored prefix.
			cachedRows = first.promptLen - rows
			target = min(target, 8)
			if len(s.waiting) >= target || (!sharedPage && !sharedOpening(s.waiting, cachedRows)) {
				return
			}
			collectPages = true
		} else {
			target = min(target, budget/rows)
		}
		extendAt = 3
		window = 3 * time.Millisecond
	} else if !d.model.mlaCompact {
		// Late prompts run in small chunks between decode steps.
		// Estimate how many equal prompts can share grouped experts
		// before the first decode.
		q := d.model.qwen35
		budget := min(s.cfg.TokenBudget, s.cfg.PrefillBatch)
		rows := first.promptLen - 1 // reserve the sampling token
		if q == nil || !q.mlx4Experts || d.paged == nil || d.experts != nil ||
			budget < 2*groupedExpertRows || rows < groupedExpertRows || rows > budget ||
			first.preempted || first.mtp || first.drafts {
			return
		}
		// Both the calibrated and default tile widths can collect peers
		// for two passes. TokenBudget still limits each pass independently.
		peerRows := min(budget, metalBatchTile)
		if budget == metalBatchTile/2 || budget == metalBatchTile {
			peerRows = 2 * budget
		}
		peers := min(target, peerRows/rows)
		target = 2
		if peers > 2 && d.model.groupsMLX4Prompt(peers*rows) {
			target = peers
		}
	}
	deadline := first.submitted.Add(500 * time.Microsecond)
	for len(s.waiting) < target && !s.closed {
		// Extend only for a confirmed burst, always from the first arrival.
		if len(s.waiting) >= extendAt && (!collectPages || sharedOpening(s.waiting, cachedRows)) {
			deadline = first.submitted.Add(window)
		}
		remaining := time.Until(deadline)
		if remaining <= 0 || first.ctx.Err() != nil {
			return
		}
		s.mu.Unlock()
		select {
		case <-s.wake:
		case <-s.stop:
		case <-time.After(remaining):
		}
		s.mu.Lock()
	}
}

func (s *BatchScheduler) admit(step *batchIteration, running []*scheduledBatchRequest) []*scheduledBatchRequest {
	s.mu.Lock()
	if s.checkWaiting {
		s.checkWaiting = false
		s.waiting = slices.DeleteFunc(s.waiting, func(r *scheduledBatchRequest) bool {
			if err := r.ctx.Err(); err != nil {
				r.finish(err)
				return true
			}
			return false
		})
	}
	if len(running) == 0 && len(s.waiting) > 0 {
		s.waitForPromptPeers(step.lastShared, step.sharedPage)
		s.sawShortPrompt = false
		step.sharedPage = false
	}
	empty := len(s.waiting) == 0
	s.mu.Unlock()
	// A submitted step has moved its stream past the position on record.
	// Take its result before the decoder does anything else.
	if step.pendingAhead() {
		return running
	}
	// After a KV retry, keep draining cancellations while waiting for a
	// running request to release its slot.
	if step.pressureAt != 0 && len(running) >= step.pressureAt {
		return running
	}
	step.pressureAt = 0
	if empty {
		return running
	}
	admit := s.cfg.Admit
	state := AdmissionState{Running: len(running), StepEWMA: step.decodeEWMA}
	if admit != nil {
		for i, r := range running {
			tokens := r.admissionTokens()
			if i == 0 || tokens < state.ShortestKV {
				state.ShortestKV = tokens
			}
			state.KVTokens += tokens
		}
	}
	for len(running) < s.cfg.TokenBudget {
		s.mu.Lock()
		if s.closed || len(s.waiting) == 0 {
			s.mu.Unlock()
			break
		}
		next := s.waiting[0]
		// The cancellation callback may still be waiting for this lock.
		if err := next.ctx.Err(); err != nil {
			s.waiting = slices.Delete(s.waiting, 0, 1)
			s.mu.Unlock()
			next.finish(err)
			continue
		}
		streams := min(len(running)+len(s.waiting), max(1, s.mtpSlots))
		suppressDraft := min(s.mtpSlots, s.cfg.TokenBudget) >= batchedLookupSaturation &&
			len(running)+len(s.waiting) >= batchedLookupSaturation
		waiting := s.waiting
		s.mu.Unlock()
		index := s.selectAdmission(step, running, state, waiting)
		if index < 0 {
			step.admitLimit = len(running)
			next.waitedForAdmission = true
			break
		}
		next = waiting[index]
		if err := next.ctx.Err(); err != nil {
			s.removeWaiting(index, false)
			next.finish(err)
			continue
		}
		if suppressDraft {
			// A saturated batch uses an ordinary slot and its target
			// prefix without building a draft cache it cannot use.
			next.mtp = false
		}
		if len(running) >= step.admitLimit {
			step.admitLimit = 0
		} else {
			// The queue alone does not say how many streams will decode.
			streams = min(streams, step.admitLimit)
		}
		if next.mtp && streams < len(step.mtpGates) {
			next.mtp = step.mtpGates[streams].admits(len(next.history), step.metrics.Generated)
		}
		var seq gpudecode.BatchSequence
		if d, ok := s.dec.(*batchedMetalDecoder); ok && len(running) == 0 && step.lastRow.buf != nil {
			if replay := d.reserveReplay(next, step.lastRow); replay != nil {
				seq = replay
				s.configureSequence(next, seq)
			}
		}
		if seq == nil {
			seq = s.reserve(next)
		}
		if seq == nil {
			if len(running) != 0 {
				waiting[0].waitedForAdmission = true
				// Passing a blocked head may use an available slot, but must
				// not evict an active request merely to get that slot.
				if index != 0 {
					return running
				}
				return s.preempt(step, running)
			}
			s.removeWaiting(index, false)
			next.finish(fmt.Errorf("nlp/gpu: batch scheduler has no available decoder slots"))
			continue
		}
		s.removeWaiting(index, true)
		next.waitedForAdmission = false
		next.seq = seq
		step.recordPrefixHit(seq.Len())
		running = append(running, next)
		if next.promptLen <= shortBurstPrompt && next.pos == 0 && next.batchPrompt() {
			s.sawShortPrompt = true
		}
		next.burstLeader = len(running) == 1 && s.startColdBurst(next, step.lastShared)
		if next.burstLeader && len(waiting) > 1 {
			// Even a one-token reply must not cause another queued
			// request from this burst to run alone.
			step.lastShared = time.Now()
			break
		}
		if next.resident != nil {
			// Sample before another admission can reuse the output buffer.
			break
		}
		if admit != nil {
			tokens := next.admissionTokens()
			if state.Running == 0 || tokens < state.ShortestKV {
				state.ShortestKV = tokens
			}
			state.Running++
			state.KVTokens += tokens
		}
	}
	return running
}

// firstResponseLimit bounds the optional first-response policy
// independently of ordinary prompt collection. At 112 tokens the
// mapped Q4_K layouts changed greedy decisions on replay or prefill.
func (d *batchedMetalDecoder) firstResponseLimit() int {
	if d.mlx4PromptPeers {
		return d.densePromptLimit()
	}
	if d.shortPrefillTile != 64 || d.sampleRowLimit != 64 || !d.model.denseQwen35() {
		return 0
	}
	switch d.model.d {
	case 2048, 4096:
		return 3 * metalKVPageTokens
	}
	return 0
}

// startColdBurst gives one new short request a solo prefill. The next
// admission still reserves the other streams before the leader finishes.
func (s *BatchScheduler) startColdBurst(r *scheduledBatchRequest, lastShared time.Time) bool {
	if !s.cfg.PreferFirstResponse || s.cfg.PreferPrefillThroughput || !r.submitted.After(lastShared) ||
		r.pos != 0 || !r.batchPrompt() || r.deferredTokens != 0 || r.end <= r.promptLen || r.end-r.promptLen > 8 {
		return false
	}
	d, ok := s.dec.(*batchedMetalDecoder)
	return ok && len(d.slots) >= 4 &&
		min(s.cfg.TokenBudget, s.cfg.PrefillBatch) == metalBatchTile &&
		r.promptLen > 2*metalKVPageTokens && r.promptLen <= d.firstResponseLimit()
}

func (b *batchIteration) admitKV(dec gpudecode.BatchedLlama, running []*scheduledBatchRequest, next *scheduledBatchRequest) bool {
	paged, ok := dec.(pagedKVAdmitter)
	if !ok {
		return true
	}
	b.kvReservations = slices.Grow(b.kvReservations[:0], len(running))[:len(running)]
	_, concurrent := dec.(concurrentPromptDecoder)
	_, prefill := dec.(gpudecode.BatchedLlamaPrefiller)
	reuse := next.reusePrompt && !next.mtp
	for i, request := range running {
		reservation := pagedKVReservation{seq: request.seq, tokens: max(request.pos+1, len(request.history))}
		if concurrent && prefill && request.reusePrompt && !request.mtp &&
			len(request.history) > sharedPromptBlock && request.pos < len(request.history)-1 {
			reservation.prefix = request.history[:len(request.history)-1]
		}
		b.kvReservations[i] = reservation
	}
	allowed := paged.canAdmitKV(b.kvReservations, next.history, reuse, next.lora)
	clear(b.kvReservations)
	return allowed
}

func (r *scheduledBatchRequest) admissionTokens() int {
	// A running sequence will cache the remainder of an admitted prompt or
	// replay. Include it before the scheduler grants more slots.
	return max(r.pos, len(r.history)-1)
}

func (s *BatchScheduler) preempt(step *batchIteration, running []*scheduledBatchRequest) []*scheduledBatchRequest {
	if s.cfg.Preempt == nil {
		return running
	}
	metrics := s.Metrics()
	metrics.Running = len(running)
	if !s.cfg.Preempt(metrics) {
		return running
	}
	for i := len(running) - 1; i >= 0; i-- {
		r := running[i]
		if r.preempted {
			continue
		}
		// Prefer a one-time recompute over evicting the same request repeatedly.
		r.seq.Release()
		s.mu.Lock()
		admit := s.waiting[0]
		s.mu.Unlock()
		next := s.reserve(admit)
		if next == nil {
			r.finish(fmt.Errorf("nlp/gpu: batch scheduler could not reserve the released slot"))
			return slices.Delete(running, i, i+1)
		}
		r.seq, r.pos, r.preempted, r.promptRemembered = nil, 0, true, false
		s.mu.Lock()
		s.waiting = slices.Delete(s.waiting, 0, 1)
		s.enqueueLocked(r)
		s.mu.Unlock()
		admit.seq = next
		step.recordPrefixHit(next.Len())
		running[i] = admit
		return running
	}
	return running
}

func (s *BatchScheduler) yieldKVSlot(running []*scheduledBatchRequest) []*scheduledBatchRequest {
	last := len(running) - 1
	r := running[last]
	r.seq.Release()
	r.seq, r.pos, r.preempted, r.promptRemembered = nil, 0, true, false
	s.mu.Lock()
	s.enqueueLocked(r)
	s.mu.Unlock()
	return slices.Delete(running, last, last+1)
}

// Memory warnings on macOS come and go within seconds while an application
// fills most of the memory, so a pause of minutes means a lasting shortage.
const (
	kvGrowthPoll  = 100 * time.Millisecond
	kvGrowthLimit = 5 * time.Minute
)

// waitForKVGrowth holds the last running request while macOS warns about
// memory. No other request can give up pages for it, and failing it would lose
// a prompt that may have taken an hour. It reports whether to try the step
// again. A refused reservation has not changed the sequence. Background prompts
// do not wait, since dropping one frees memory and loses no request.
func (s *BatchScheduler) waitForKVGrowth(step *batchIteration, r *scheduledBatchRequest) bool {
	if step.kvPausedSince.IsZero() {
		step.kvPausedSince = time.Now()
	} else if time.Since(step.kvPausedSince) >= kvGrowthLimit {
		return false
	}
	select {
	case <-s.stop:
	case <-r.ctx.Done():
	case <-time.After(kvGrowthPoll):
	}
	return true
}

func (r *scheduledBatchRequest) hasOutputSpace() bool {
	space := cap(r.stream.tokens) - len(r.stream.tokens)
	// A draft can commit two tokens. Wait for room instead of advancing
	// the target alone and abandoning its draft cache.
	return space > 0 && (space > 1 || !r.mtp || r.end-len(r.history) <= 1)
}

func (r *scheduledBatchRequest) readyToDecode() bool {
	return !r.lastToken.IsZero() && r.pos+1 == len(r.history) && r.hasOutputSpace()
}

const (
	shortBurstPrompt = 2*metalKVPageTokens + 1 // reserve the last token for sampling
	longBurstPrompt  = 3 * metalBatchTile / 4
)

// shortBeforeLong lets short requests reach their sampling rows before
// an unrelated long prompt fills a tile. The next mixed step can make
// progress on the long prompt while those requests generate.
func (b *batchIteration) shortBeforeLong(running []*scheduledBatchRequest, rows, ctxSize int, lastShared time.Time) bool {
	if b.deferPrompts || rows != metalBatchTile || len(running) < 2 || len(running) > 8 {
		return false
	}
	d, ok := b.mixed.(*batchedMetalDecoder)
	if !ok || d.firstResponseLimit() == 0 {
		return false
	}
	shortRows := 0
	long := false
	for i, r := range running {
		if r.pos != 0 || !r.batchPrompt() || r.promptLen != len(r.history) || !r.hasOutputSpace() || r.queuedPrefix != 0 ||
			len(b.prefillWait) != 0 && b.prefillWait[i] || len(b.prefillEnd) != 0 && b.prefillEnd[i] != 0 {
			return false
		}
		switch {
		case r.promptLen <= shortBurstPrompt:
			// A one-page MLX4 prompt changed a greedy continuation
			// when the first row group varied with arrival order.
			if d.mlx4PromptPeers && r.promptLen <= metalKVPageTokens {
				return false
			}
			if r.end <= r.promptLen || r.end-r.promptLen > 8 || r.deferredTokens != 0 || b.promptStop(r, 0, ctxSize) != r.promptLen-1 {
				return false
			}
			shortRows += r.promptLen - 1
		case r.promptLen >= longBurstPrompt:
			// Never defer the same prompt again, even if the shorter
			// streams are cancelled and another group arrives.
			if !r.submitted.After(lastShared) {
				return false
			}
			long = true
		default:
			return false
		}
	}
	return long && shortRows > 0 && shortRows <= metalBatchTile/2
}

// coldGroup returns the number of complete prefixes to run after the
// leader. If two passes are necessary, finish the older half first so
// they can be sampled without waiting for the second pass.
func (b *batchIteration) coldGroup(running []*scheduledBatchRequest, rows, ctxSize int) int {
	if rows != metalBatchTile || len(running) < 7 || len(running) > 15 {
		return 0
	}
	d, ok := b.mixed.(*batchedMetalDecoder)
	if !ok {
		return 0
	}
	limit := d.firstResponseLimit()
	half := (len(running) + 1) / 2
	var used [2]int
	for i, r := range running {
		if r.end <= r.promptLen || r.end-r.promptLen > 2 || !r.hasOutputSpace() ||
			!b.coldPrefix(r, i, ctxSize, limit) {
			return 0
		}
		used[i/half] += r.promptLen - 1
	}
	// Keep both projections at least half full. Splitting a shorter
	// tail changed a greedy continuation at 80 tokens.
	if min(used[0], used[1]) < rows/2 || max(used[0], used[1]) > rows || used[0]+used[1] <= rows {
		return 0
	}
	return half
}

func (b *batchIteration) coldPrefix(r *scheduledBatchRequest, i, ctxSize, limit int) bool {
	return r.pos == 0 && r.batchPrompt() && r.promptLen > 2*metalKVPageTokens && r.promptLen <= limit &&
		(len(b.prefillWait) == 0 || !b.prefillWait[i]) && (len(b.prefillEnd) == 0 || b.prefillEnd[i] == 0) &&
		b.promptStop(r, 0, ctxSize) == r.promptLen-1
}

// A mixed step can split cold Qwen3.5 prefixes across many small
// projections. Finish short replies first if even the full mixed budget
// cannot cover the prefixes before the last reply ends. Only older rows
// may delay the waiting group, so new arrivals cannot extend its wait.
func (b *batchIteration) drainShortBatch(running []*scheduledBatchRequest, budget, chunk, ctxSize int) bool {
	d, ok := b.mixed.(*batchedMetalDecoder)
	active := len(b.ready)
	if !ok || active == 0 || chunk < 1 || chunk > qwenMixedRows {
		return false
	}
	// Outside the first-response profile only MLX4 uses this policy.
	if !d.mlx4PromptPeers && !b.ready[0].burstLeader && !b.ready[0].shortGroup {
		return false
	}
	// Once the leader finishes, spread the remaining prefixes across
	// at most two prompt passes. Each pass still has its own row limit.
	if active == 1 && b.ready[0].burstLeader && len(running) >= 4 && len(running) <= 16 {
		budget *= 2
	} else if (active > 4 || len(running)-active != 4) && !b.ready[0].shortGroup {
		return false
	}
	limit := d.firstResponseLimit()
	steps, rows := 0, 0
	for i, r := range running {
		if i < active {
			if r != b.ready[i] || r.end-r.promptLen > 8 || r.deferredTokens != 0 || r.preempted || r.drafts || r.mtp {
				return false
			}
			steps = max(steps, r.end-len(r.history))
			continue
		}
		if !b.coldPrefix(r, i, ctxSize, limit) {
			return false
		}
		rows += r.promptLen - 1
	}
	return steps > 0 && rows > chunk*steps && rows <= budget
}

func (b *batchIteration) build(running []*scheduledBatchRequest, budget, prefillBatch, chunk int, canPrefill, spreadPrefill bool, ctxSize int) {
	b.tokenBudget = budget
	b.sampleBatch = false
	hadPrompts := len(b.prefill) > 0
	if b.shortPass {
		// A calibrated mixed pass can be nearly as large as the
		// prompt tile. Give the long prompt one mixed tile while
		// scoring the short rows, then resume the usual budget.
		chunk = min(chunk, qwenMixedRows)
		b.shortPass = false
	}
	afterLeader := len(b.ready) == 1 && b.ready[0].burstLeader && b.ready[0].seq == nil
	finishing := b.finishMTP
	b.finishMTP = nil
	b.mergeChunk = 0
	b.saveShared = false
	lastShared := b.lastShared
	if len(running) > 1 {
		b.lastShared = time.Now()
	}
	clear(b.ready)
	clear(b.prefill)
	clear(b.seqs)
	b.ready, b.prefill = b.ready[:0], b.prefill[:0]
	b.seqs, b.tokens = b.seqs[:0], b.tokens[:0]
	groupCount := 0
	add := func(r *scheduledBatchRequest, n int) {
		b.seqs = append(b.seqs, r.seq)
		if groupCount == len(b.groups) {
			b.groups = append(b.groups, nil)
		}
		group := slices.Grow(b.groups[groupCount][:0], n)[:n]
		for i, token := range r.history[r.pos : r.pos+n] {
			group[i] = int32(token)
		}
		b.groups[groupCount] = group
		groupCount++
	}
	// A one-token prompt also uses the decode kernel. Wait until a
	// stream has emitted its first token before giving it priority.
	// Prompt rows of the previous step are still on record here.
	relax := b.targetStep > 0 && b.stepCredit < 0 && hadPrompts
	decodeOnly := (b.deferPrompts || relax) && slices.ContainsFunc(running, (*scheduledBatchRequest).readyToDecode)
	longestPrompt := 0
	for _, r := range running {
		if decodeOnly && !r.readyToDecode() {
			continue
		}
		if b.checkpointSpacing > 0 && r.pos > 0 && r.pos == r.shiftBoundary(ctxSize) {
			if seq, ok := r.seq.(interface{ rememberShiftState() }); ok {
				seq.rememberShiftState()
			}
		}
		pending := len(r.history) - r.pos - 1
		longestPrompt = max(longestPrompt, pending)
		final := pending == 0
		if !r.hasOutputSpace() {
			continue
		}
		if !canPrefill || final {
			b.ready = append(b.ready, r)
			b.tokens = append(b.tokens, int32(r.history[r.pos]))
			add(r, 1)
		}
	}
	if decodeOnly || !canPrefill || len(running) == 0 {
		return
	}
	remaining := budget - len(b.ready)
	// A stream with a full output buffer contributes no decode row this pass.
	if len(b.ready) > 0 {
		if longestPrompt > 0 && b.drainShortBatch(running, min(budget, prefillBatch), chunk, ctxSize) {
			return
		}
		if b.mixed != nil && longestPrompt > 0 {
			chunk = b.mixed.mixedPromptRows(len(b.ready), chunk, longestPrompt)
		}
		remaining = min(remaining, chunk)
	} else {
		remaining = min(remaining, prefillBatch)
	}
	if len(b.ready) == 0 && spreadPrefill && longestPrompt >= longBurstPrompt-1 &&
		b.shortBeforeLong(running, remaining, ctxSize, lastShared) {
		b.shortPass = true
		for _, r := range running {
			if r.promptLen <= shortBurstPrompt {
				b.prefill = append(b.prefill, r)
				add(r, r.promptLen-1)
			}
		}
		return
	}
	if afterLeader && len(b.ready) == 0 && spreadPrefill {
		if count := b.coldGroup(running, remaining, ctxSize); count > 0 {
			for _, r := range running[:count] {
				r.shortGroup = true
				b.prefill = append(b.prefill, r)
				add(r, r.promptLen-1)
			}
			return
		}
	}
	if longestPrompt > 0 && b.canSampleTogether(running, remaining, ctxSize) {
		b.sampleBatch = true
		for _, r := range running {
			if len(b.ready) > 0 && r == b.ready[0] {
				continue // Its decode row is already first in the batch.
			}
			b.prefill = append(b.prefill, r)
			add(r, len(r.history)-r.pos)
		}
		return
	}
	pending := 0
	spreadPrefill = spreadPrefill && len(b.ready) == 0
	if spreadPrefill {
		for i, r := range running {
			if len(b.prefillWait) != 0 && b.prefillWait[i] {
				continue
			}
			if len(b.prefillEnd) != 0 && b.prefillEnd[i] > 0 && r.pos >= b.prefillEnd[i] {
				continue
			}
			if r.pos < len(r.history)-1 && r.pos < ctxSize {
				pending++
			}
		}
	}
	start := b.nextPrefill % len(running)
	finishIndex := -1
	if finishing != nil && finishing.mtp && !finishing.preempted && finishing.pos > 0 && len(b.ready) == 0 {
		finishIndex = b.finishPromptIndex(running, finishing, remaining)
		if finishIndex >= 0 {
			start = finishIndex
		}
	}
	for i := 0; i < len(running) && remaining > 0; i++ {
		j := (start + i) % len(running)
		r := running[j]
		if len(b.prefillWait) != 0 && b.prefillWait[j] {
			continue
		}
		// Reserve the last history token for sampling rather than discarding
		// its prediction in a prompt-only step.
		n := min(remaining, len(r.history)-r.pos-1, ctxSize-r.pos)
		if len(b.prefillEnd) != 0 && b.prefillEnd[j] > 0 {
			n = min(n, b.prefillEnd[j]-r.pos)
		}
		if n <= 0 {
			continue
		}
		n = min(n, b.promptStop(r, r.pos, ctxSize)-r.pos)
		if spreadPrefill {
			// Give each pending prompt a share of the rows in this pass.
			n = min(n, 1+(remaining-1)/pending)
			pending--
		}
		// Include the sampling row only if the remaining prompt fits.
		if len(running) == 1 && n < remaining && r.pos+n+1 == r.promptLen && b.canSamplePrefill(r, ctxSize) {
			n++
		}
		if len(running) == 1 && len(b.ready) == 0 && n == prefillBatch {
			b.saveShared = b.firstSharedChunk(r, n)
			if merged := b.mergedRows(r, n, ctxSize); merged > n {
				n, b.mergeChunk = merged, n
			}
		}
		b.prefill = append(b.prefill, r)
		add(r, n)
		remaining -= n
		if j != finishIndex {
			b.nextPrefill = j + 1
		}
		left := len(r.history) - r.pos - n - 1
		// MTP cannot combine these prompt groups on Metal. Sample the
		// chosen stream before spending unused rows on a different prompt.
		if j == finishIndex && left == 0 {
			break
		}
		// Spend up to two more groups to produce the first response,
		// then rotate the other pending prompts so they can decode together.
		if len(running) > 1 && r.mtp && r.lora == nil && !r.preempted && !r.submitted.Before(b.lastMTPFirst) &&
			len(b.ready) == 0 && remaining == 0 && left > 0 && left <= 2*n {
			b.finishMTP = r
		}
		// Let the next mixed step finish a short remainder instead of
		// rotating past it. Reserve the sampling token as usual.
		if remaining == 0 && len(b.ready) > 0 && b.mixed != nil && b.checkpointSpacing == 0 && left > 0 && left <= n/8 {
			b.nextPrefill = j
		}
	}
}

// promptStop returns the end of the next prompt chunk that starts at pos,
// before the row limit of a pass is applied.
func (b *batchIteration) promptStop(r *scheduledBatchRequest, pos, ctxSize int) int {
	stop := min(len(r.history)-1, ctxSize)
	if b.checkpointSpacing == 0 {
		return stop
	}
	if r.reusePrompt && !r.mtp {
		stop = min(stop, b.nextQwenPromptCheckpoint(pos, len(r.history)-1))
		if !r.preempted && r.queuedPrefix > pos {
			stop = min(stop, r.queuedPrefix)
		}
		if media := r.mediaBoundary(pos); media > pos && b.checkpointLimit >= 0 {
			stop = min(stop, media)
		}
	}
	if boundary := r.shiftBoundary(ctxSize); boundary > pos {
		stop = min(stop, boundary)
	}
	return stop
}

// A request that arrives during a merged pass waits for all of its chunks.
// Keep passes short for a while after requests ran side by side.
const mergeQuietTime = time.Minute

// mergedRows extends a lone prompt up to a required checkpoint. A
// shorter chunk is eligible only at the end of the prompt, immediately
// before the token reserved for sampling.
func (b *batchIteration) mergedRows(r *scheduledBatchRequest, chunk, ctxSize int) int {
	rows := chunk
	if b.mergeRows < 2*chunk || r.mtp || r.background || !b.lastShared.IsZero() && time.Since(b.lastShared) < mergeQuietTime {
		return rows
	}
	merger, ok := b.mixed.(expertMerger)
	if !ok || !merger.canMergeExperts(r.seq, chunk) {
		return rows
	}
	// A second MLX4 chunk can save a shared page during its
	// recurrent scan. Otherwise keep the first chunk checkpoint.
	if b.saveShared {
		d, ok := b.mixed.(*batchedMetalDecoder)
		header := r.mergedHeaderEnd()
		end := len(r.history) - 1
		if !ok || r.drafts || chunk != metalBatchTile/2 || end > 2*chunk ||
			header <= chunk || header >= end || !d.model.groupsMLX4Prompt(chunk) {
			return rows
		}
	}
	for rows+chunk <= b.mergeRows {
		pos := r.pos + rows
		if b.savesPrompt(r, pos, chunk) || pos == r.shiftBoundary(ctxSize) {
			break
		}
		next := b.promptStop(r, pos, ctxSize) - pos
		if next < chunk {
			if next > 0 && pos+next == len(r.history)-1 && merger.canMergeExpertTail(rows, chunk, next) {
				rows += next
			}
			break
		}
		rows += chunk
	}
	return rows
}

// savesPrompt reports whether advancePrefill saves the state at pos after a
// chunk that ends there.
func (b *batchIteration) savesPrompt(r *scheduledBatchRequest, pos, chunk int) bool {
	queued := r.queuedPrefix
	if r.preempted {
		queued = 0
	}
	if queued == pos {
		return true
	}
	end := len(r.history) - 1
	if b.checkpointSpacing == 0 || !r.reusePrompt || pos >= end || pos != b.nextQwenPromptCheckpoint(pos-chunk, end) {
		return false
	}
	return pos == r.sharedPrefix-r.sharedPrefix%b.checkpointSpacing && b.checkpointSlots != 1 || b.keepPromptCheckpoint(pos, end, queued)
}

// expertMerger is a decoder that can read each expert once for several
// chunks of a prompt.
type expertMerger interface {
	canMergeExperts(seq gpudecode.BatchSequence, chunk int) bool
	canMergeExpertTail(fullRows, chunk, tail int) bool
	prefillMergedExperts(seq gpudecode.BatchSequence, prompt []int32, chunk int, prefix []int) error
}

// A shorter runnable prompt can take the extra turn if its remaining
// rows fit the budget. Otherwise resume rotation from the original cursor.
func (b *batchIteration) finishPromptIndex(running []*scheduledBatchRequest, finishing *scheduledBatchRequest, budget int) int {
	left := len(finishing.history) - finishing.pos - 1
	candidate, shorter := -1, -1
	for i, r := range running {
		if len(b.prefillWait) != 0 && b.prefillWait[i] {
			continue
		}
		if len(b.prefillEnd) != 0 && b.prefillEnd[i] > 0 && r.pos >= b.prefillEnd[i] {
			continue
		}
		if r == finishing {
			candidate = i
		} else if pending := len(r.history) - r.pos - 1; pending > 0 && pending < left {
			shorter, left = i, pending
		}
	}
	if candidate < 0 || shorter < 0 {
		return candidate
	}
	if left <= budget && !running[shorter].preempted {
		return shorter
	}
	return -1
}

func (r *scheduledBatchRequest) greedy() bool {
	return r.logprobs < 0 && len(r.logitBias) == 0 && (r.sampler == nil || fastGreedySampler(r.sampler))
}

func (b *batchIteration) canSamplePrefill(r *scheduledBatchRequest, ctxSize int) bool {
	if r.promptLen != len(r.history) || r.end <= r.promptLen || r.mtp || r.background {
		return false
	}
	if r.pos > 0 && (r.drafts || r.preempted) {
		return false
	}
	if r.drafts && b.draft.PrefillChunk > 0 && r.promptLen > b.draft.PrefillChunk {
		return false
	}
	d, ok := b.mixed.(*batchedMetalDecoder)
	rows := r.promptLen - r.pos
	if !ok || !d.predictPrompt(rows, r.pos, r.drafts) {
		return false
	}
	// Only score complete text suffixes. A remainder from a previous
	// scheduler step may have used a different projection width.
	if d.denseSampleRows > 0 && (len(r.media) > 0 || r.pos != r.stream.CachedPromptTokens()) {
		return false
	}
	if len(r.media) > 0 && (d.llamaSampleMin > 0 || d.sampleRowLimit > 0 && (d.model.denseQwen35() || d.model.qwen35.mlx4Experts)) {
		return false
	}
	if b.checkpointSpacing > 0 {
		// A context shift needs a separate private copy at this boundary.
		if r.shiftBoundary(ctxSize) == r.promptLen-1 {
			return false
		}
		if r.drafts || r.preempted {
			return false
		}
		// An extension continues the live scan at its current position.
		// It only needs a replay buffer when snapshots are enabled.
		if r.pos > 0 || b.needsReplay(r) {
			return d.model.qwen35 != nil && d.canPrefillScores(rows, r.pos)
		}
	}
	return r.greedy() || !r.drafts && d.canPrefillScores(rows, r.pos)
}

func (b *batchIteration) needsReplay(r *scheduledBatchRequest) bool {
	return b.checkpointSpacing > 0 && r.reusePrompt && b.checkpointLimit >= 0
}

// Keep the entire batch within the measured dense prompt tile. A
// partial prompt must still reserve its final token for a later step.
func (b *batchIteration) canSampleTogether(running []*scheduledBatchRequest, budget, ctxSize int) bool {
	if len(running) < 2 {
		return false
	}
	d, ok := b.mixed.(*batchedMetalDecoder)
	if !ok || d.paged == nil {
		return false
	}
	reuse := running[0].reusePrompt
	limit := budget
	if len(b.ready) > 0 {
		// Keep one live stream and one complete prompt in the same
		// eight-row tile. Wider batches can delay the next live token.
		if (d.denseSampleRows == 0 && !d.mlx4PromptPeers) || len(b.ready) != 1 || len(running) != 2 {
			return false
		}
		active := b.ready[0]
		if !active.readyToDecode() || active.resident != nil || active.drafts || active.mtp ||
			active.background || active.preempted || active.reusePrompt != reuse || reuse && !active.promptRemembered {
			return false
		}
		limit = min(limit, 7)
	}
	qwen3 := d.qwen3PromptPeers()
	if qwen3 {
		// Keep the sampling row separate on 8B. Joint scoring
		// changed a greedy continuation on a six-token prompt.
		if d.model.d != 2560 || len(running) > qwen3PeerLimit {
			return false
		}
	} else if d.denseSampleRows > 0 {
		// Score already admitted prompts without extending the collection
		// window. Larger groups can pay more for another projection tile
		// than they save by skipping the decode pass.
		if len(running) > 4 {
			return false
		}
	} else {
		if d.sampleRowLimit == 0 || !d.model.denseQwen35() ||
			reuse && (!b.needsReplay(running[0]) || d.model.qwen35.taps <= 1) {
			return false
		}
		longest := 0
		for _, r := range running {
			longest = max(longest, r.promptLen-r.pos)
		}
		peers, rows := d.densePeerLimits(len(running), longest)
		if len(running) > peers {
			return false
		}
		limit = min(limit, rows, d.model.qwen35.prefillRows)
	}
	total := 0
	for i, r := range running {
		// Prefix discovery also allocates these lists for unrelated prompts.
		if len(b.prefillWait) != 0 && b.prefillWait[i] || len(b.prefillEnd) != 0 && b.prefillEnd[i] != 0 || r.queuedPrefix > 0 {
			return false
		}
		if len(b.ready) > 0 {
			if r == b.ready[0] {
				continue
			}
			if r.pos != r.stream.CachedPromptTokens() {
				return false
			}
		}
		// Keep short remainders from earlier prefill chunks on the
		// regular path. Only the admission position qualifies.
		if qwen3 && (r.promptLen-r.pos > qwen3PromptLimit(r.pos) || r.pos != r.stream.CachedPromptTokens()) {
			return false
		}
		if !r.batchPrompt() || r.reusePrompt != reuse || !reuse && r.pos != 0 {
			return false
		}
		// The combined scan saves only the state before the sampling row.
		// A required earlier checkpoint needs a separate pass.
		if reuse && b.promptStop(r, r.pos, ctxSize) != r.promptLen-1 {
			return false
		}
		rows := r.promptLen - r.pos
		if d.denseSampleRows > 0 && rows > 12 {
			return false
		}
		if rows > limit-total || r.promptLen > ctxSize ||
			!r.hasOutputSpace() || !b.canSamplePrefill(r, ctxSize) {
			return false
		}
		total += rows
	}
	return true
}

// Use emit for the final row of each group, just like samplePrefill.
// Only the preceding rows count toward the prefill metric.
func (b *batchIteration) sampleTogether() error {
	greedy := true
	for _, r := range b.ready {
		greedy = greedy && r.greedy()
	}
	for _, r := range b.prefill {
		greedy = greedy && r.greedy()
	}
	var replay [][]int
	d := b.mixed.(*batchedMetalDecoder)
	if b.prefill[0].reusePrompt && d.model.qwen35 != nil {
		// The leading decode row does not publish a new prompt snapshot.
		replay = make([][]int, len(b.seqs))
		for i, r := range b.prefill {
			replay[len(b.ready)+i] = r.history[:r.promptLen-1]
		}
	}
	next, logits, err := d.selectedStep(b.seqs, b.groups[:len(b.seqs)], 0, greedy, replay)
	if err != nil {
		return err
	}
	for _, r := range b.prefill {
		b.metrics.PrefillTokens += uint64(r.promptLen - 1 - r.pos)
		r.pos = r.promptLen - 1
		if seq, ok := r.seq.(promptBatchSequence); ok && r.reusePrompt && replay == nil && r.ctx.Err() == nil {
			seq.RememberPrompt(r.history)
		}
		r.promptRemembered = r.reusePrompt
	}
	b.ready = append(b.ready, b.prefill...)
	return b.emit(next, logits, greedy)
}

// samplePrefill samples the final prompt row. Keep prefill time out of
// the ordinary decode measurements used by admission and prompt lookup.
func (b *batchIteration) samplePrefill(prefiller gpudecode.BatchedLlamaPrefiller) error {
	r := b.prefill[0]
	greedy := r.greedy()
	var next []int32
	var logits gpudecode.BatchLogits
	var err error
	var replay []int
	if b.needsReplay(r) {
		replay = r.history[:len(r.history)-1]
	}
	if greedy && replay == nil {
		next, err = prefiller.Prefill(b.seqs, b.groups[:1])
	} else {
		mode := prefillScores
		if greedy {
			mode = prefillArgmax
		}
		next, logits, err = b.mixed.(*batchedMetalDecoder).prefill(b.seqs, b.groups[:1], mode, replay)
	}
	if err != nil {
		return err
	}
	// emit advances the sampling row and applies the same bias, sampler
	// and logprob handling as an ordinary decode.
	r.pos = len(r.history) - 1
	b.metrics.PrefillTokens += uint64(len(b.groups[0]) - 1)
	if seq, ok := r.seq.(promptBatchSequence); ok && r.reusePrompt && r.ctx.Err() == nil {
		if replay == nil {
			seq.RememberPrompt(r.history)
		}
		r.promptRemembered = true
	}
	b.ready = append(b.ready, r)
	b.rememberRow(logits)
	return b.emit(next, logits, greedy)
}

// cacheBatchPrompts appends prompt rows whose logits will never be sampled.
func cacheBatchPrompts(prefiller gpudecode.BatchedLlamaPrefiller, active []gpudecode.BatchSequence, prompts [][]int32) error {
	if cache, ok := prefiller.(interface {
		prefillBatchCache([]gpudecode.BatchSequence, [][]int32) error
	}); ok {
		return cache.prefillBatchCache(active, prompts)
	}
	_, err := prefiller.Prefill(active, prompts)
	return err
}

// A resident sampling pass does not contribute a decode timing.
func (b *batchIteration) residentPrompt() *metalBatchLogits {
	if len(b.ready) == 1 {
		return b.ready[0].resident
	}
	return nil
}

func (b *batchIteration) execute(dec gpudecode.BatchedLlama, prefiller gpudecode.BatchedLlamaPrefiller, solo bool, mode SpeculativeMode) error {
	if row := b.residentPrompt(); row != nil {
		b.ready[0].resident = nil
		b.ready[0].promptRemembered = true
		return b.emit(nil, residentPromptLogits{row}, false)
	}
	// Every model pass can overwrite either decoder-owned output buffer.
	b.lastRow = metalReplayRow{}
	if paged, ok := dec.(interface {
		reserveBatchKV([]gpudecode.BatchSequence, [][]int32) error
	}); ok {
		if err := paged.reserveBatchKV(b.seqs, b.groups[:len(b.seqs)]); err != nil {
			return err
		}
	}
	b.prepareGuidedMasks(solo)
	if b.sampleBatch {
		return b.sampleTogether()
	}
	if solo && len(b.prefill) == 1 && b.prefill[0].pos+len(b.groups[0]) == len(b.prefill[0].history) {
		return b.samplePrefill(prefiller)
	}
	rows := len(b.ready)
	greedy, verifiable := true, true
	for _, r := range b.ready {
		if r.reusePrompt && !r.promptRemembered && r.pos+1 == len(r.history) {
			if seq, ok := r.seq.(promptBatchSequence); ok {
				seq.RememberPrompt(r.history[:r.pos])
				r.promptRemembered = true
			}
		}
		if r.pos+1 == len(r.history) && !r.greedy() {
			greedy = false
			verifiable = verifiable && r.lookup != nil
		}
		// Decoders without a prefiller read prompts token by token. Such a
		// row has nothing to emit yet, so it cannot join a window.
		verifiable = verifiable && r.pos+1 == len(r.history)
	}
	if solo && greedy && rows == 1 && len(b.prefill) == 0 && b.ready[0].drafts && mode == SpeculativeDraft {
		return b.draftStep(dec, b.draft)
	}
	if solo && verifiable && rows == 1 && len(b.prefill) == 0 && b.ready[0].lookup != nil && mode != SpeculativeOff {
		return b.lookupStep(dec, mode)
	}
	if verifiable && rows > 1 && len(b.prefill) == 0 {
		if lookup, ok := dec.(groupedLookupDecoder); ok {
			if used, err := b.groupedLookupStep(dec, lookup, mode); used {
				return err
			}
		}
	}
	var next []int32
	var logits gpudecode.BatchLogits
	var err error
	total := rows
	for i := range b.prefill {
		total += len(b.groups[rows+i])
	}
	if b.mergeChunk > 0 {
		var prefix []int
		if b.saveShared {
			r := b.prefill[0]
			prefix = r.history[:r.mergedHeaderEnd()]
		}
		if err := b.mixed.(expertMerger).prefillMergedExperts(b.seqs[0], b.groups[0], b.mergeChunk, prefix); err != nil {
			return err
		}
	} else if d, prefix := b.scanHeader(solo, total); prefix != nil {
		_, _, err = d.prefill(b.seqs, b.groups[:1], prefillCache, prefix)
	} else if len(b.prefill) > 0 && rows > 0 && b.mixed != nil && b.mixed.canMix(rows, total) {
		next, logits, err = b.mixed.mixedStep(b.seqs, b.groups[:len(b.seqs)], rows, greedy)
	} else {
		if len(b.prefill) > 0 {
			if err := cacheBatchPrompts(prefiller, b.seqs[rows:], b.groups[rows:len(b.seqs)]); err != nil {
				return err
			}
		}
		if rows > 0 {
			if mode == SpeculativeMTP && greedy {
				if used, err := b.mtpStep(dec.(mtpBatchDecoder)); used {
					b.advancePrefill(rows)
					return err
				}
			}
			switch {
			case greedy && len(b.prefill) == 0:
				next, err = b.decodeOrdinary(dec, rows)
			case greedy:
				next, err = dec.Decode(b.seqs[:rows], b.tokens[:rows])
			case len(b.prefill) == 0:
				return b.decodeSampled(dec, rows)
			default:
				logits, err = dec.Logits(b.seqs[:rows], b.tokens[:rows])
			}
		}
	}
	if err != nil {
		return err
	}
	b.advancePrefill(rows)
	if rows == 0 {
		return nil
	}
	return b.emit(next, logits, greedy)
}

func (r *scheduledBatchRequest) rememberBlockPrefix(length int, kind checkpointKind) {
	if seq, ok := r.seq.(interface{ rememberBlockPrefix([]int, checkpointKind) }); ok {
		seq.rememberBlockPrefix(r.history[:length], kind)
	}
}

func (b *batchIteration) advancePrefill(rows int) {
	for i, r := range b.prefill {
		n := len(b.groups[rows+i])
		b.metrics.PrefillTokens += uint64(n)
		r.pos += n
		queued := r.queuedPrefix
		if r.preempted {
			queued = 0
		}
		if queued == r.pos || b.checkpointSpacing > 0 && r.reusePrompt && r.mediaBoundary(r.pos-1) == r.pos {
			r.rememberBlockPrefix(r.pos, branchCheckpoint)
			continue
		}
		if b.saveShared && b.mergeChunk == 0 {
			r.rememberBlockPrefix(r.pos, sharedCheckpoint)
			continue
		}
		if b.mergeChunk > 0 {
			n = b.mergeChunk // the stop follows from the last chunk alone
		}
		end := len(r.history) - 1
		if b.checkpointSpacing == 0 || !r.reusePrompt || r.pos >= end || r.pos != b.nextQwenPromptCheckpoint(r.pos-n, end) {
			continue
		}
		if shared := r.sharedPrefix - r.sharedPrefix%b.checkpointSpacing; r.pos == shared && b.checkpointSlots != 1 {
			r.rememberBlockPrefix(r.pos, sharedCheckpoint)
		} else if b.keepPromptCheckpoint(r.pos, end, queued) {
			kind := periodicCheckpoint
			// A follow-up with another ending often misses the last full
			// page. The stop before it still matches.
			last := end - end%sharedPromptBlock
			if r.pos == last || b.nextQwenPromptCheckpoint(r.pos, end) == last {
				kind = tailCheckpoint
			}
			// Tag an existing stop at or before halfway. Splitting a
			// projection here would change both its cost and its rounding.
			if d, ok := b.mixed.(*batchedMetalDecoder); ok && d.replayDepth >= 3 {
				half := end / 2
				if r.pos == half-half%b.checkpointSpacing {
					kind = midpointCheckpoint
				}
			}
			r.rememberBlockPrefix(r.pos, kind)
		} else if seq, ok := r.seq.(interface{ parkPromptCheckpoint([]int) }); ok {
			seq.parkPromptCheckpoint(r.history[:r.pos])
		}
	}
}

func (b *batchIteration) emit(next []int32, logits gpudecode.BatchLogits, greedy bool) error {
	b.scoreStride = 0
	if !greedy {
		b.samplingRows = slices.Grow(b.samplingRows[:0], len(b.ready))[:len(b.ready)]
		for i, r := range b.ready {
			b.samplingRows[i] = batchSamplingRow{
				ctx: r.ctx, history: r.samplingHistory(), sampler: r.sampler, logprobs: r.logprobs, bias: r.logitBias,
				enabled: r.pos+1 >= len(r.history),
			}
		}
		picks, used, err := b.maskedDraw(logits)
		clear(b.samplingRows)
		if used {
			logits.Free()
			if err != nil {
				return err
			}
			next, greedy = picks, true
		}
	}
	width := 0
	if !greedy {
		width = logits.Cols()
		size := logits.Rows() * width
		b.host = slices.Grow(b.host[:0], size)[:size]
		err := logits.DownloadF32(b.host)
		logits.Free()
		if err != nil {
			return err
		}
		b.samplerLogits = slices.Grow(b.samplerLogits[:0], width)[:width]
	}
	now := time.Now()
	for i, r := range b.ready {
		r.pos++
		if err := r.ctx.Err(); err != nil {
			r.finish(err)
			continue
		}
		if r.pos < len(r.history) {
			continue
		}
		sampler := r.sampler
		var token int
		var scores []TokenLogprob
		if greedy {
			token = int(next[i])
			if r.logprobs >= 0 && b.scoreStride > 0 && token >= 0 {
				scores = make([]TokenLogprob, 0, r.logprobs+1)
				start := i * b.scoreStride
				for j := start; j <= start+r.logprobs && b.scoreIDs[j] >= 0; j++ {
					scores = append(scores, TokenLogprob{ID: int(b.scoreIDs[j]), Logprob: b.scoreValues[j]})
				}
			}
		} else {
			row := b.host[i*width:][:width]
			var mask []uint32
			if guide, ok := sampler.(deviceGuidedSampler); ok && r.logprobs >= 0 {
				mask = guide.GuidedMask()
				if len(mask) != (width+31)/32 {
					r.finish(fmt.Errorf("nlp/gpu: batch guide mask does not match vocabulary size %d", width))
					continue
				}
			}
			token = sampleBatchRow(sampler, row, b.samplerLogits, r.samplingHistory(), r.logitBias)
			if r.logprobs >= 0 && uint(token) < uint(width) {
				scores = batchHostLogprobs(row, mask, r.logitBias, token, r.logprobs)
			}
		}
		b.emitToken(r, token, scores, now)
	}
	return nil
}

func (b *batchIteration) emitToken(r *scheduledBatchRequest, token int, scores []TokenLogprob, now time.Time) {
	if token < 0 || token > math.MaxInt32 {
		r.finish(fmt.Errorf("nlp/gpu: batch sampler returned invalid token %d", token))
		return
	}
	r.history = append(r.history, token)
	if r.lastToken.IsZero() {
		b.metrics.LastTTFT = now.Sub(r.submitted)
		if r.mtp {
			b.lastMTPFirst = now
		}
	} else {
		b.metrics.LastITL = now.Sub(r.lastToken)
	}
	r.lastToken = now
	b.metrics.Generated++
	r.stream.tokens <- BatchToken{ID: token, Logprobs: scores}
	if r.control.Stop(token, r.sampler) || (len(r.history) == r.end && r.deferredTokens == 0) {
		r.finish(nil)
	}
}
