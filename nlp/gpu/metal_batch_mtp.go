package gpu

import (
	"fmt"
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// Draft KV is append-only. It can trail the target by one token after an
// accepted draft. The last two target residuals stay resident for catch-up.
type metalMTPSlot struct {
	position, lagToken int
}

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
		input = append([]int{seq.mtp.lagToken}, tokens...)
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

func (m *metalBatchMTP) predict(batch *metalLookupBatch) ([]int32, error) {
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
	for _, span := range spans {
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
		if err := r.Blit(d.dx.b, (span.start+span.rows-1)*d.d, d.mo.b, i*d.d, d.d); err != nil {
			return nil, err
		}
	}
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, len(spans), d.v)
	if err != nil {
		return nil, err
	}
	if err := firstErr(d.norm(r, d.mo.b, d.gFinal.b, nil, d.xn.b, len(spans)), recordBarrier(r),
		d.recordLogits(r, logits, len(spans))); err != nil {
		return nil, err
	}
	if err := r.Finish(); err != nil {
		return nil, err
	}
	m.pending = m.pending[:0]
	picks := make([]int32, len(spans))
	return picks, batchArgmax(logits, d.v, picks)
}

// verifyMTP drafts at most one token per slot and verifies the draft rows in
// the same target pass as the other ready greedy slots.
func (b *batchedMetalDecoder) verifyMTP(active []gpudecode.BatchSequence, tokens []int32, enabled []bool) ([][]int, []bool, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(active) != len(enabled) || len(active) >= batchedLookupRows {
		return nil, nil, fmt.Errorf("nlp/gpu: invalid Metal MTP batch")
	}
	if err := b.prepare(active, tokens); err != nil {
		return nil, nil, err
	}
	m, d := b.mtp, b.model
	var draft metalLookupBatch
	var owners [batchedLookupRows]int
	var proposed [batchedLookupRows]bool
	var windows [batchedLookupRows][2]int
	var inputs [batchedLookupRows][]int
	capacity := batchedLookupRows - len(active)
	for i, s := range b.active[:len(active)] {
		windows[i][0] = int(tokens[i])
		inputs[i] = windows[i][:1]
		if !enabled[i] || s.mtp == nil || draft.groups == capacity {
			continue
		}
		if s.length-s.mtp.position < 0 || s.length-s.mtp.position > 1 {
			return nil, nil, fmt.Errorf("nlp/gpu: draft position %d cannot verify target position %d", s.mtp.position, s.length)
		}
		var pending [2]int
		pending[1] = int(tokens[i])
		window := pending[1:]
		if s.mtp.position == s.length-1 {
			pending[0] = s.mtp.lagToken
			window = pending[:]
		}
		owners[draft.groups] = i
		draft.append(&metalBatchSequence{slot: s.slot, length: s.mtp.position}, window, uint32(s.slot*m.draft.maxLen*m.draft.kvDim))
	}
	if draft.groups == 0 {
		picks, err := b.decodePrepared(len(active))
		if err != nil {
			return nil, nil, err
		}
		for i, pick := range picks {
			windows[i][0] = int(pick)
		}
		return inputs[:len(active)], proposed[:len(active)], nil
	}

	picks, err := m.predict(&draft)
	if err != nil {
		return nil, nil, err
	}
	for i, pick := range picks {
		row := owners[i]
		windows[row][1] = int(pick)
		inputs[row] = windows[row][:]
		proposed[row] = true
		b.active[row].mtp.position = b.active[row].length + 1
	}
	captured, err := m.capture.ensure(&d.ops, (len(active)+len(picks))*d.d)
	if err != nil {
		return nil, nil, err
	}
	verified, err := b.verifyWindows(active, inputs[:len(active)], captured)
	if err != nil {
		return nil, nil, err
	}
	b.keepMTPCarry(verified, inputs[:len(active)])
	return verified, proposed[:len(active)], nil
}

// keepMTPCarry notes which verified rows the next draft of each slot needs.
func (b *batchedMetalDecoder) keepMTPCarry(verified, inputs [][]int) {
	start := 0
	for i, accepted := range verified {
		s := b.active[i]
		if s.mtp != nil {
			if s.length-s.mtp.position > 1 {
				s.mtp = nil
			} else {
				b.mtp.pending = append(b.mtp.pending, mtpCarry{s.slot, s.length - len(accepted), start, len(accepted)})
				s.mtp.lagToken = inputs[i][len(accepted)-1]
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
	if err := b.forward(b.tokens[:rows], b.states[:2*rows], logits, nil, nil, captured); err != nil {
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
