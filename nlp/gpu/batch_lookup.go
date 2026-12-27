package gpu

import (
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/generation"
)

// SpeculativeMode selects a scheduler's draft policy.
type SpeculativeMode string

const (
	// SpeculativeOff uses ordinary decoding.
	SpeculativeOff SpeculativeMode = "off"
	// SpeculativeAuto uses prompt lookup when recent copy windows pay for themselves.
	SpeculativeAuto SpeculativeMode = "auto"
	// SpeculativePromptLookup verifies recurring prompt text without adaptive gating.
	SpeculativePromptLookup SpeculativeMode = "prompt-lookup"
	// SpeculativeMTP verifies drafts from the checkpoint's Qwen MTP head.
	SpeculativeMTP SpeculativeMode = "mtp"
)

const (
	servingDraftTokens = 24
	servingNgramTokens = 8
	batchedLookupRows  = 48
	// At this many active Metal sequences, verification competes for
	// compute with ordinary decode and can prolong the whole batch.
	batchedLookupSaturation = 16
	batchedLookupRecovery   = 32
)

// NgramMode selects how a fixed-length suffix produces speculative tokens.
type NgramMode uint8

const (
	// NgramSimple searches backwards for the most recent matching suffix.
	NgramSimple NgramMode = iota
	// NgramMapK indexes one continuation per key, preferring prompt matches.
	NgramMapK
	// NgramMapK4V tracks up to four continuations and requires a dominant one.
	NgramMapK4V
	// NgramMod chains next-token predictions from successive matching suffixes.
	NgramMod
)

// NgramLookup configures fixed-length prompt matching for greedy verification.
// The zero value leaves the scheduler's variable-length lookup in place.
type NgramLookup struct {
	// Size is the number of tokens in the suffix to match (1–1024).
	Size int
	// Draft is the maximum continuation length (1–1024, or zero to disable NgramMod). The verification
	// budget can shorten each proposal.
	Draft int
	// MinHits is the required number of earlier occurrences (at least one, zero for NgramMod).
	MinHits int
	// MinDraft is the minimum chain length for NgramMod (0–1024).
	// A complete Draft also qualifies when MinDraft exceeds Draft.
	MinDraft int
	// Mode selects the matching algorithm. The default is NgramSimple.
	Mode NgramMode
}

func (n NgramLookup) valid() bool {
	if n.Size < 1 || n.Size > 1024 || n.Draft > 1024 {
		return false
	}
	if n.Mode == NgramMod {
		return n.MinHits == 0 && n.Draft >= 0 && n.MinDraft >= 0 && n.MinDraft <= 1024
	}
	return n.Mode <= NgramMapK4V && n.Draft > 0 && n.MinHits > 0 && n.MinDraft == 0
}

// simpleDraft searches backwards, excluding the initial token and the
// current suffix. The newest sample participates in the key but cannot
// be copied as part of the continuation.
func (cfg NgramLookup) simpleDraft(history []int, limit int) []int {
	n, past := cfg.Size, len(history)-1
	if cfg.Draft < n || past <= n+cfg.Draft+1 || cfg.MinHits > past-n-1 {
		return nil
	}
	key := history[len(history)-n:]
	from, hits := 0, 0
	for end := past - 1; end > n; end-- {
		if history[end-1] != key[n-1] || !slices.Equal(history[end-n:end], key) {
			continue
		}
		if hits == 0 {
			from = end
			if past-from < n {
				return nil
			}
		}
		hits++
		if hits == cfg.MinHits {
			stop := from + min(cfg.Draft, limit, past-from)
			return history[from:stop:stop]
		}
	}
	return nil
}

func pauseLookupUnderLoad(running []*scheduledBatchRequest) SpeculativeMode {
	for _, r := range running {
		if gate := r.lookup; gate != nil {
			// Give smaller batches time to measure ordinary decode again
			// before spending GPU work on another speculative probe.
			gate.armed = false
			gate.shadow = nil
			gate.confirmed = 0
			gate.ordinary = 0
			gate.recent = [4]time.Duration{}
			gate.windows = 0
			gate.savings = 0
			gate.probeAt = max(gate.probeAt, len(r.history)-r.promptLen+batchedLookupRecovery)
		}
	}
	return SpeculativeOff
}

type lookupBatchDecoder interface {
	supportsLookup() bool
	verifyLookup(gpudecode.BatchSequence, []int) ([]int, error)
}

type groupedLookupDecoder interface {
	verifyLookupBatch([]gpudecode.BatchSequence, [][]int) ([][]int, error)
}

// A sampledLookupDecoder lets the scheduler select the tokens of a window.
type sampledLookupDecoder interface {
	verifySampledBatch([]gpudecode.BatchSequence, [][]int, lookupPicker) ([][]int, error)
}

func (b *batchIteration) picksWindow(i int) bool { return !b.ready[i].greedy() }

// pickToken runs the sampler of a request once for each token that it will
// emit, so its random stream, penalties and grammar advance as in ordinary
// decoding.
func (b *batchIteration) pickToken(i int, accepted []int, logits gpudecode.BatchLogits) (int, error) {
	r := b.ready[i]
	if len(accepted) == 0 {
		b.pickHistory = append(b.pickHistory[:0], r.history...)
	} else {
		last := accepted[len(accepted)-1]
		control := r.control
		control.TokenCallback = nil // it runs when the token is emitted
		if control.Stop(last, r.sampler) {
			return -1, nil // the request ends before this token
		}
		b.pickHistory = append(b.pickHistory, last)
	}
	b.scoreStride = 0
	b.samplingRows = append(b.samplingRows[:0], batchSamplingRow{history: b.pickHistory, sampler: r.sampler, logprobs: -1, bias: r.logitBias, enabled: true})
	picks, used, err := b.maskedDraw(logits)
	clear(b.samplingRows)
	if used || err != nil {
		if err != nil {
			return 0, err
		}
		return int(picks[0]), nil
	}
	width := logits.Cols()
	b.host = slices.Grow(b.host[:0], width)[:width]
	b.samplerLogits = slices.Grow(b.samplerLogits[:0], width)[:width]
	if err := logits.DownloadF32(b.host); err != nil {
		return 0, err
	}
	return sampleBatchRow(r.sampler, b.host, b.samplerLogits, b.pickHistory, r.logitBias), nil
}

// decodePlain decodes one token per request without a draft and shows it to
// the lookup gates.
func (b *batchIteration) decodePlain(dec gpudecode.BatchedLlama, rows int, start time.Time, adaptive bool) error {
	greedy := !slices.ContainsFunc(b.ready[:rows], func(r *scheduledBatchRequest) bool { return !r.greedy() })
	var next []int32
	var err error
	if greedy {
		next, err = b.decodeOrdinary(dec, rows)
	} else {
		b.plainLengths = b.plainLengths[:0]
		for _, r := range b.ready[:rows] {
			b.plainLengths = append(b.plainLengths, len(r.history))
		}
		err = b.decodeSampled(dec, rows)
	}
	if err != nil {
		return err
	}
	elapsed := time.Since(start)
	for i, r := range b.ready[:rows] {
		if !adaptive || r.lookup == nil {
			continue
		}
		if greedy {
			r.lookup.observePlain(int(next[i]), elapsed)
		} else if n := b.plainLengths[i]; n < len(r.history) {
			r.lookup.observePlain(r.history[n], elapsed)
		}
	}
	if greedy {
		return b.emit(next, nil, true)
	}
	return nil
}

func (r *scheduledBatchRequest) lookupDraft(limit int, adaptive bool) []int {
	generated := len(r.history) - r.promptLen
	if generated == 0 || limit <= 0 {
		return nil
	}
	if !adaptive && r.ngram.Size != 0 {
		if r.ngram.Mode == NgramMod {
			if r.lookup.mod == nil {
				r.lookup.mod = new(ngramMod)
			}
			return r.lookup.mod.draft(r.ngram, r.history, limit)
		}
		if r.ngram.Mode != NgramSimple {
			if r.lookup.index == nil {
				r.lookup.index = new(ngramIndex)
			}
			return r.lookup.index.draft(r.ngram, r.history, r.promptLen, limit)
		}
		return r.ngram.simpleDraft(r.history, limit)
	}
	var guesses []int
	if !adaptive || r.lookup.needsLookup(generated) {
		text, copied := r.history, r.promptLen
		from, size := generation.Lookup(r.history, servingNgramTokens)
		// The prompt's own spelling of a line can match just as well, but
		// only up to the next line number.
		if at, n := generation.LookupIn(r.lookupText, r.history, servingNgramTokens); n > 0 && n >= size {
			text, copied, from, size = r.lookupText, len(r.lookupText), at, n
		}
		// A full draft already in the prompt is useful for copying code.
		// Otherwise require a longer match before probing: two ordinary
		// confirmations then establish an eight-token repeat.
		promptCopy := copied-from >= servingDraftTokens
		if size > 0 && (!adaptive || r.lookup.armed || promptCopy || size >= servingNgramTokens-2) {
			end := min(from+limit, len(text))
			guesses = text[from:end:end]
		}
	}
	if adaptive {
		guesses = r.lookup.draft(guesses, generated)
	}
	return guesses[:min(limit, len(guesses))]
}

func (b *batchIteration) lookupStep(dec gpudecode.BatchedLlama, mode SpeculativeMode) error {
	r := b.ready[0]
	if err := r.ctx.Err(); err != nil {
		r.finish(err)
		return nil
	}
	limit := min(batchedLookupRows-1, b.tokenBudget-1, r.end-len(r.history)-1, cap(r.stream.tokens)-len(r.stream.tokens)-1)
	gate := r.lookup
	gate.minimum = 2
	adaptive := mode == SpeculativeAuto
	if adaptive && !gate.armed {
		limit = min(limit, 8)
	}
	start := time.Now()

	guesses := r.lookupDraft(limit, adaptive)
	b.plainSteps++
	if len(guesses) != 0 || len(gate.shadow) != 0 {
		b.plainSteps = 0 // a draft is near, so no further step runs ahead
	}
	if len(guesses) == 0 || b.pendingAhead() {
		return b.decodePlain(dec, 1, start, adaptive)
	}

	var scratch [batchedLookupRows]int
	window := append(scratch[:1], guesses...)
	window[0] = r.history[r.pos]
	var verified []int
	var err error
	if r.greedy() {
		verified, err = dec.(lookupBatchDecoder).verifyLookup(r.seq, window)
	} else {
		var batch [][]int
		b.lookupWindows = append(b.lookupWindows[:0], window)
		if batch, err = dec.(sampledLookupDecoder).verifySampledBatch(b.seqs[:1], b.lookupWindows, b); err == nil {
			verified = batch[0]
		}
		b.lookupWindows = b.lookupWindows[:0]
	}
	if err != nil {
		return err
	}
	b.emitVerified(r, verified, len(guesses), start, time.Now(), adaptive)
	return nil
}

func (b *batchIteration) emitVerified(r *scheduledBatchRequest, verified []int, proposed int, start, now time.Time, adaptive bool) {
	if proposed > 0 {
		r.stream.proposed.Add(int64(proposed))
		if gate := r.lookup; gate != nil {
			if gate.mod != nil {
				gate.mod.observe(proposed, len(verified)-1)
			} else if gate.index != nil {
				gate.index.observe(proposed, len(verified)-1)
			}
		}
	}
	if adaptive {
		r.lookup.observeDraft(len(r.history)-r.promptLen+len(verified), len(verified), now.Sub(start))
	}
	for i, token := range verified {
		if err := r.ctx.Err(); err != nil {
			r.finish(err)
			break
		}
		r.pos++
		if i+1 < len(verified) {
			r.stream.accepted.Add(1)
		}
		b.emitToken(r, token, nil, now)
		if r.seq == nil {
			break
		}
	}
}

func (b *batchIteration) groupedLookupStep(dec gpudecode.BatchedLlama, lookup groupedLookupDecoder, mode SpeculativeMode) (bool, error) {
	rows := len(b.ready)
	remaining := min(batchedLookupRows, b.tokenBudget) - rows
	if mode == "" || mode == SpeculativeOff || remaining <= 0 {
		return false, nil
	}
	for _, r := range b.ready {
		if r.lookup != nil {
			return true, b.verifyLookupGroup(dec, lookup, mode, remaining)
		}
	}
	return false, nil
}

func (b *batchIteration) verifyLookupGroup(dec gpudecode.BatchedLlama, lookup groupedLookupDecoder, mode SpeculativeMode, remaining int) error {
	rows := len(b.ready)
	b.lookupWindows = slices.Grow(b.lookupWindows[:0], rows)[:rows]
	for i, r := range b.ready {
		b.lookupWindows[i] = append(b.lookupWindows[i][:0], r.history[r.pos])
	}
	adaptive := mode == SpeculativeAuto
	start := time.Now()
	drafts := 0
	probed := false
	for i := range rows {
		row := (b.nextLookup + i) % rows
		r := b.ready[row]
		if r.lookup == nil || r.ctx.Err() != nil {
			continue
		}
		limit := min(remaining, r.end-len(r.history)-1, cap(r.stream.tokens)-len(r.stream.tokens)-1)
		probing := adaptive && !r.lookup.armed
		r.lookup.minimum = 4
		if rows >= 8 {
			r.lookup.minimum = 6
		}
		if probing {
			if probed {
				continue
			}
		}
		guesses := r.lookupDraft(limit, adaptive)
		if probing {
			// Keep enough shadow predictions to measure confidence while
			// limiting the extra GPU work of an exploratory window.
			guesses = guesses[:min(4, len(guesses))]
		}
		if len(guesses) > 0 {
			b.lookupWindows[row] = append(b.lookupWindows[row], guesses...)
			remaining -= len(guesses)
			drafts += len(guesses)
			probed = probed || probing
		}
	}
	b.nextLookup = (b.nextLookup + 1) % rows
	if drafts == 0 {
		return b.decodePlain(dec, rows, start, adaptive)
	}
	var verified [][]int
	var err error
	if slices.ContainsFunc(b.ready, func(r *scheduledBatchRequest) bool { return !r.greedy() }) {
		verified, err = dec.(sampledLookupDecoder).verifySampledBatch(b.seqs[:rows], b.lookupWindows, b)
	} else {
		verified, err = lookup.verifyLookupBatch(b.seqs[:rows], b.lookupWindows)
	}
	if err != nil {
		return err
	}
	now := time.Now()
	for i, r := range b.ready {
		proposed := len(b.lookupWindows[i]) - 1
		if proposed == 0 && adaptive && r.lookup != nil {
			r.lookup.confirmPlain(verified[i][0])
		}
		b.emitVerified(r, verified[i], proposed, start, now, adaptive && proposed != 0)
	}
	return nil
}
