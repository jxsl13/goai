package gpu

import (
	"fmt"
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Draft KV is append-only. It trails the target by the accepted drafts, whose
// rows need the target's residuals. The last two residuals stay resident for
// catch-up. Older ones are still in the capture of the verification pass.
type metalMTPSlot struct {
	position int
	tokens   [maxMTPDepth]int // the target's tokens from position on
}

// trailing returns the tokens that the draft cache has yet to consume at the
// target's length.
func (s *metalMTPSlot) trailing(length int) []int { return s.tokens[:length-s.position] }

func (s *metalBatchSequence) suspendMTP() {
	b := s.decoder
	b.mu.Lock()
	s.mtp = nil
	b.mu.Unlock()
}

type metalBatchMTP struct {
	*qwen35MetalMTP
	tail            buffer
	capture, inputs growBuffer
	// Residuals of verified rows in capture that belong in tail. The next
	// draft pass copies them.
	pending []mtpCarry
}

type mtpCarry struct{ slot, pos, start, rows int }

// recordPending copies the pending residuals. The caller clears pending once
// the submission has completed.
func (m *metalBatchMTP) recordPending(r recorder) error {
	for _, c := range m.pending {
		if err := m.recordCarry(r, m.capture.b, c.slot, c.pos, c.start, c.rows); err != nil {
			return err
		}
	}
	return nil
}

// settleMTP copies the pending residuals in a submission of its own, before
// anything but a draft pass reads or writes tail or overwrites capture.
func (b *batchedMetalDecoder) settleMTP() error {
	if b.mtp == nil || len(b.mtp.pending) == 0 {
		return nil
	}
	for _, c := range b.mtp.pending {
		if s := b.slots[c.slot]; s != nil && s.mtp != nil && s.length-s.mtp.position > 1 {
			if err := b.mtp.catchUp(s, c.start); err != nil {
				return err
			}
		}
	}
	r, err := b.model.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	if err := firstErr(b.mtp.recordPending(r), r.Finish()); err != nil {
		return err
	}
	b.mtp.pending = b.mtp.pending[:0]
	return nil
}

// catchUp consumes all but the last trailing token. The capture, but not tail,
// holds their residuals from row start on.
func (m *metalBatchMTP) catchUp(seq *metalBatchSequence, start int) error {
	d, rows := m.draft, seq.length-seq.mtp.position-1
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	inputs, err := m.inputs.ensure(&d.ops, rows*d.d)
	if err != nil {
		return err
	}
	if err := m.uploadEmbeddings(seq.mtp.tokens[:rows]); err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	if err := r.Blit(m.capture.b, start*d.d, inputs, 0, rows*d.d); err != nil {
		return err
	}
	if err := m.recordMerge(r, inputs, 0, rows); err != nil {
		return err
	}
	if err := firstErr(m.recordCache(r, seq.mtp.position, seq.slot, rows), r.Finish()); err != nil {
		return err
	}
	seq.mtp.position += rows
	seq.mtp.tokens[0] = seq.mtp.tokens[rows]
	return nil
}

func (b *batchedMetalDecoder) mtpSlots() int { return len(b.slots) }

func (b *batchedMetalDecoder) enableMTP() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.mtp != nil {
		return nil
	}
	if b.paged != nil {
		return fmt.Errorf("nlp/gpu: paged Metal KV does not support MTP")
	}
	d := b.model
	if d == nil || d.qwen35 == nil || d.qwen35.loadMTP == nil {
		return fmt.Errorf("nlp/gpu: MTP requires a Qwen3.5 checkpoint with an MTP head")
	}
	model, err := d.qwen35.loadMTP()
	if err != nil {
		return err
	}
	m := &metalBatchMTP{qwen35MetalMTP: model}
	m.tail, err = d.ops.scratchBuffer(2 * d.d * len(b.slots))
	if err != nil {
		m.release()
		return err
	}
	b.mtp = m
	return nil
}

func (m *metalBatchMTP) release() {
	m.capture.release()
	m.inputs.release()
	if m.tail != nil {
		m.tail.Release()
	}
	m.qwen35MetalMTP.release()
}

// Copy only the committed draft KV. If it trails the target by one
// row, the follower will catch up using its copied carry and lag token.
func (m *metalBatchMTP) recordFork(r recorder, source, target, position int) error {
	d := m.draft
	stride := d.maxLen * d.kvDim
	if position > 0 {
		layer := d.blocks[0]
		for _, kv := range []buffer{layer.kC, layer.vC} {
			if err := r.Blit(kv, source*stride, kv, target*stride, position*d.kvDim); err != nil {
				return err
			}
		}
	}
	width := 2 * d.d
	return r.Blit(m.tail, source*width, m.tail, target*width, width)
}

func (m *metalBatchMTP) recordCarry(r recorder, captured buffer, slot, pos, start, rows int) error {
	width := m.draft.d
	dst := slot * 2 * width
	if rows >= 2 {
		return r.Blit(captured, (start+rows-2)*width, m.tail, dst, 2*width)
	}
	if pos == 0 {
		return firstErr(
			r.Blit(m.zero, 0, m.tail, dst, width),
			r.Blit(captured, start*width, m.tail, dst+width, width),
		)
	}
	return firstErr(
		r.Blit(m.tail, dst+width, m.tail, dst, width),
		r.Blit(captured, start*width, m.tail, dst+width, width),
	)
}

func (m *metalBatchMTP) recordInputs(r recorder, inputs buffer, start, slot, pos, rows int) error {
	width := m.draft.d
	if pos == 0 && rows == 1 {
		return r.Blit(m.zero, 0, inputs, start*width, width)
	}
	return r.Blit(m.tail, (2*slot+2-rows)*width, inputs, start*width, rows*width)
}

// prefill aligns the draft cache with committed prompt rows. Hidden row i
// from the target is paired with the embedding of token i+1. The rows start
// at row first of captured.
func (m *metalBatchMTP) prefill(seq *metalBatchSequence, tokens []int, pos int, captured buffer, first int) error {
	d := m.draft
	if seq.mtp.position < pos-1 || seq.mtp.position > pos {
		return fmt.Errorf("nlp/gpu: draft position %d cannot continue target position %d", seq.mtp.position, pos)
	}
	input := tokens
	if seq.mtp.position == pos-1 {
		input = append([]int{seq.mtp.tokens[0]}, tokens...)
	}
	carryRows := 1 + len(input) - len(tokens)
	rows, width := len(input), d.d
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	inputs, err := m.inputs.ensure(&d.ops, rows*width)
	if err != nil {
		return err
	}
	if err := m.uploadEmbeddings(input); err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	if err := m.recordInputs(r, inputs, 0, seq.slot, pos, carryRows); err != nil {
		return err
	}
	if len(tokens) > 1 {
		if err := r.Blit(captured, first*width, inputs, carryRows*width, (len(tokens)-1)*width); err != nil {
			return err
		}
	}
	if err := m.recordMerge(r, inputs, 0, rows); err != nil {
		return err
	}
	if err := m.recordCache(r, seq.mtp.position, seq.slot, rows); err != nil {
		return err
	}
	if err := m.recordCarry(r, captured, seq.slot, pos, first, len(tokens)); err != nil {
		return err
	}
	if err := r.Finish(); err != nil {
		return err
	}
	seq.mtp.position = pos + len(tokens)
	return nil
}

// predict runs the draft head over the tokens of each group and returns the
// pick after its last one. It leaves that row's output in m.inputs. A chained
// pass continues from it: group i takes row chain[i], which is at least i.
func (m *metalBatchMTP) predict(batch *metalLookupBatch, chain []int) ([]int32, error) {
	d, rows := m.draft, batch.rows
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return nil, err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	inputs, err := m.inputs.ensure(&d.ops, rows*d.d)
	if err != nil {
		return nil, err
	}
	if err := m.uploadEmbeddings(batch.tokens[:rows]); err != nil {
		return nil, err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return nil, err
	}
	defer r.Free()
	if err := m.recordPending(r); err != nil {
		return nil, err
	}
	spans := batch.spans[:batch.groups]
	for i, span := range spans {
		if chain != nil {
			if chain[i] != i {
				if err := r.Blit(inputs, chain[i]*d.d, inputs, i*d.d, d.d); err != nil {
					return nil, err
				}
			}
			continue
		}
		if span.rows > 2 {
			at := slices.IndexFunc(m.pending, func(c mtpCarry) bool { return c.slot == span.slot })
			if at < 0 || m.pending[at].rows != span.rows {
				return nil, fmt.Errorf("nlp/gpu: missing residuals for %d draft rows", span.rows)
			}
			if err := r.Blit(m.capture.b, m.pending[at].start*d.d, inputs, span.start*d.d, span.rows*d.d); err != nil {
				return nil, err
			}
			continue
		}
		if err := m.recordInputs(r, inputs, span.start, span.slot, span.pos, span.rows); err != nil {
			return nil, err
		}
	}
	if err := m.recordMerge(r, inputs, 0, rows); err != nil {
		return nil, err
	}
	attention, ok := r.(metalBatchAttention)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: MTP requires batched Metal attention")
	}
	s, err := d.qwen35.scratch(&d.ops, rows)
	if err != nil {
		return nil, err
	}
	features, err := d.modelRecorders(r)
	if err != nil {
		return nil, err
	}
	layer := d.blocks[0]
	if err := firstErr(d.recordBatchedQwen35Attention(r, attention, s, layer, rows, batch.states[:2*rows]),
		recordBarrier(r), d.recordFFNSublayer(r, features.experts, layer, rows), recordBarrier(r)); err != nil {
		return nil, err
	}
	for i, span := range spans {
		last := (span.start + span.rows - 1) * d.d
		if err := firstErr(r.Blit(d.dx.b, last, d.mo.b, i*d.d, d.d), r.Blit(d.dx.b, last, inputs, i*d.d, d.d)); err != nil {
			return nil, err
		}
	}
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, len(spans), d.v)
	if err != nil {
		return nil, err
	}
	if err := firstErr(d.norm(r, d.mo.b, d.gFinal.b, nil, d.xn.b, len(spans)), recordBarrier(r),
		d.recordLogits(r, greedyLogits{logits}, len(spans))); err != nil {
		return nil, err
	}
	if err := r.Finish(); err != nil {
		return nil, err
	}
	m.pending = m.pending[:0]
	picks := make([]int32, len(spans))
	return picks, batchArgmax(logits, d.v, picks)
}

// verifyMTP drafts up to depths[i] tokens for slot i and verifies them in the
// same target pass as the other ready greedy slots. It returns the emitted
// tokens and the number of drafts per slot.
func (b *batchedMetalDecoder) verifyMTP(active []gpudecode.BatchSequence, tokens []int32, depths []int) ([][]int, []int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(active) != len(depths) || len(active) >= batchedLookupRows {
		return nil, nil, fmt.Errorf("nlp/gpu: invalid Metal MTP batch")
	}
	if err := b.prepare(active, tokens); err != nil {
		return nil, nil, err
	}
	windows, proposed, err := b.draftMTP(tokens, depths)
	if err != nil {
		return nil, nil, err
	}
	if slices.Max(proposed) > 0 {
		verified, err := b.verifyDrafts(active, windows)
		return verified, proposed, err
	}
	picks, err := b.decodePrepared(len(active))
	if err != nil {
		return nil, nil, err
	}
	for i, pick := range picks {
		windows[i][0] = int(pick)
	}
	return windows, proposed, nil
}

// draftMTP returns a window per prepared slot, its token followed by drafts,
// and the number of drafts.
func (b *batchedMetalDecoder) draftMTP(tokens []int32, depths []int) (windows [][]int, proposed []int, err error) {
	m, active := b.mtp, b.active[:len(tokens)]
	var draft metalLookupBatch
	var owners []int
	proposed = make([]int, len(active))
	inputs := make([][]int, len(active))
	rows := len(active)
	for i, s := range active {
		inputs[i] = append(make([]int, 0, 1+maxMTPDepth), int(tokens[i]))
		if depths[i] <= 0 || s.mtp == nil {
			continue
		}
		if lag := s.length - s.mtp.position; lag < 0 || lag > maxMTPDepth {
			return nil, nil, fmt.Errorf("nlp/gpu: draft position %d cannot verify target position %d", s.mtp.position, s.length)
		}
		window := append(slices.Clone(s.mtp.trailing(s.length)), int(tokens[i]))
		if rows == batchedLookupRows || draft.rows+len(window) > batchedLookupRows {
			break
		}
		rows++
		owners = append(owners, i)
		draft.append(&metalBatchSequence{slot: s.slot, length: s.mtp.position}, window, uint32(s.slot*m.draft.maxLen*m.draft.kvDim))
	}
	if draft.groups == 0 {
		return inputs, proposed, nil
	}
	picks, err := m.predict(&draft, nil)
	if err != nil {
		return nil, nil, err
	}
	for _, row := range owners {
		active[row].mtp.position = active[row].length + 1
	}
	for {
		var next metalLookupBatch
		var chain, chained []int
		for i, row := range owners {
			s := active[row]
			inputs[row] = append(inputs[row], int(picks[i]))
			proposed[row]++
			// The cache row of a chained draft comes from the draft's own
			// output. If the target accepts it, catch-up replaces the row.
			if at := s.length + proposed[row]; proposed[row] < min(depths[row], maxMTPDepth) && at < m.draft.maxLen && rows < batchedLookupRows {
				rows++
				chain, chained = append(chain, i), append(chained, row)
				next.append(&metalBatchSequence{slot: s.slot, length: at}, inputs[row][proposed[row]:], uint32(s.slot*m.draft.maxLen*m.draft.kvDim))
			}
		}
		if len(chain) == 0 {
			return inputs, proposed, nil
		}
		owners = chained
		if picks, err = m.predict(&next, chain); err != nil {
			return nil, nil, err
		}
	}
}

// verifyDrafts runs the target over windows and keeps the residuals that the
// next drafts need.
func (b *batchedMetalDecoder) verifyDrafts(active []gpudecode.BatchSequence, windows [][]int) ([][]int, error) {
	d, rows := b.model, 0
	for _, window := range windows {
		rows += len(window)
	}
	captured, err := b.mtp.capture.ensure(&d.ops, rows*d.d)
	if err != nil {
		return nil, err
	}
	verified, err := b.verifyWindows(active, windows, captured, nil)
	if err != nil {
		return nil, err
	}
	b.keepMTPCarry(verified, windows)
	return verified, nil
}

// keepMTPCarry notes which verified rows the next draft of each slot needs.
func (b *batchedMetalDecoder) keepMTPCarry(verified, inputs [][]int) {
	start := 0
	for i, accepted := range verified {
		s := b.active[i]
		if s.mtp != nil {
			// The residuals of this pass must cover the lag.
			if lag := s.length - s.mtp.position; lag > len(accepted) {
				s.mtp = nil
			} else {
				copy(s.mtp.tokens[:], inputs[i][len(accepted)-lag:len(accepted)])
				b.mtp.pending = append(b.mtp.pending, mtpCarry{s.slot, s.length - len(accepted), start, len(accepted)})
			}
		}
		start += len(inputs[i])
	}
}

// drafting reports whether an active slot still holds a draft cache.
func (b *batchedMetalDecoder) drafting(rows int) bool {
	return slices.ContainsFunc(b.active[:rows], func(s *metalBatchSequence) bool { return s.mtp != nil })
}

// decodeBesideMTP is an ordinary greedy step that also advances the draft
// caches, so drafting can continue afterwards. The duration is that of an
// ordinary step without drafts.
func (b *batchedMetalDecoder) decodeBesideMTP(active []gpudecode.BatchSequence, tokens []int32) (_ []int32, _ time.Duration, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.prepare(active, tokens); err != nil {
		return nil, 0, err
	}
	// The previous cycle caused this work. Keep it out of the measured step.
	if err := firstErr(b.settleFolds(), b.settleMTP()); err != nil {
		return nil, 0, err
	}
	d, rows := b.model, len(active)
	started := time.Now()
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, rows, d.v)
	if err != nil {
		return nil, 0, err
	}
	captured, err := b.mtp.capture.ensure(&d.ops, rows*d.d)
	if err != nil {
		return nil, 0, err
	}
	defer func() {
		if err != nil {
			b.invalidateRecurrent(rows)
		}
	}()
	if err := b.forward(b.tokens[:rows], b.states[:2*rows], greedyLogits{logits}, nil, nil, captured); err != nil {
		return nil, 0, err
	}
	picks := make([]int32, rows)
	if err := batchArgmax(logits, d.v, picks); err != nil {
		return nil, 0, err
	}
	elapsed := time.Since(started)
	if rows == 1 && d.ops.asyncEncode {
		// Without drafts, a lone stream records this step during the last one.
		elapsed -= b.recording
	}
	for row, s := range b.active[:rows] {
		if s.mtp != nil {
			if err := b.mtp.prefill(s, []int{int(tokens[row])}, s.length, captured, row); err != nil {
				return nil, 0, err
			}
		}
		s.length++
	}
	return picks, elapsed, nil
}
