package gpu

import (
	"fmt"
	"slices"
)

type qwen35BatchRecorder interface {
	qwen35SlotRecorder
	GatedDeltaHistory(qkv, history buffer, keep, width, stride int, spans [][4]uint32) error
	PrepareBatchedGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer,
		rows, keyHeads, valueHeads, taps, qkvStride int, states []uint32) error
	PrepareGatedDeltaSpans128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer,
		rows, keyHeads, valueHeads, taps, qkvStride int, spans [][4]uint32) error
	GatedDeltaSpans128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads int, spans [][4]uint32) error
	VerifyGatedDeltaSpans128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads int, spans [][4]uint32) error
	BatchedGatedDelta128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads int, states []uint32) error
}

type qwen35SlotRecorder interface {
	gatedDeltaRecorder
	PrepareGatedDeltaSlot128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer,
		rows, keyHeads, valueHeads, taps, qkvStride, slot, start int) error
	GatedDeltaSlot128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads, slot, start int, reset bool) error
	MHAF16KVSlot(q, k, v, out buffer, row, kvOff, sq, sk, heads, kvHeads, dk int, scale float32) error
}

// Each slot gets a contiguous prompt chunk so projections reuse their weights
// and the gated delta scan can advance all rows in a single dispatch per layer.
func (b *batchedMetalDecoder) prefillQwen35(prompts [][]int32, predict bool) ([]int32, error) {
	if b.paged != nil || len(prompts) > 1 && b.mtp == nil {
		return b.prefillQwen35Batch(prompts, predict)
	}
	if err := b.settleMTP(); err != nil {
		return nil, err
	}
	d := b.model
	q := d.qwen35
	var result []int32
	if predict {
		result = make([]int32, len(prompts))
	}
	tokens := make([]int, 0, q.prefillRows)
	for i, prompt := range prompts {
		seq := b.active[i]
		for start := 0; start < len(prompt); {
			end := min(start+q.prefillRows, len(prompt))
			tokens = tokens[:0]
			for _, token := range prompt[start:end] {
				tokens = append(tokens, int(token))
			}
			logitRows := 0
			if predict && end == len(prompt) {
				logitRows = 1
			}
			var capture buffer
			var err error
			if seq.mtp != nil {
				capture, err = b.mtp.capture.ensure(&d.ops, len(tokens)*d.d)
			}
			pos := seq.length + start
			if err == nil {
				err = b.prefillQwen35Chunk(tokens, seq.slot, pos, logitRows, d.logits.b, capture, false)
			}
			if err == nil && capture != nil {
				err = b.mtp.prefill(seq, tokens, pos, capture, 0)
			}
			if err == nil && logitRows != 0 {
				err = batchArgmax(d.logits.b, d.v, result[i:i+1])
			}
			if err != nil {
				b.invalidateRecurrent(i + 1)
				return nil, err
			}
			start = end
		}
	}
	for i, prompt := range prompts {
		b.active[i].length += len(prompt)
	}
	return result, nil
}

const qwen35BatchPrefillRows = 2048

func (b *batchedMetalDecoder) prefillQwen35Batch(prompts [][]int32, predict bool) ([]int32, error) {
	d := b.model
	tokens, states := b.promptInputs(qwen35BatchPrefillRows)
	spans := make([]metalTokenSpan, 0, len(prompts))
	var selected, finished []int
	var picks, result []int32
	if predict {
		selected = make([]int, 0, len(prompts))
		finished = make([]int, 0, len(prompts))
		picks = make([]int32, len(prompts))
		result = make([]int32, len(prompts))
	}
	offsets := make([]int, len(prompts))
	remaining := len(prompts)
	for remaining > 0 {
		tokens, states, spans = tokens[:0], states[:0], spans[:0]
		selected, finished = selected[:0], finished[:0]
		for i, prompt := range prompts {
			n := min(len(prompt)-offsets[i], d.qwen35.prefillRows, qwen35BatchPrefillRows-len(tokens))
			if n == 0 {
				continue
			}
			seq := b.active[i]
			span := metalTokenSpan{start: len(tokens), rows: n, slot: seq.slot, pos: seq.length + offsets[i]}
			spans = append(spans, span)
			base := b.cacheBase(seq)
			for j, token := range prompt[offsets[i] : offsets[i]+n] {
				tokens = append(tokens, int(token))
				states = append(states, base, uint32(span.pos+j))
			}
			offsets[i] += n
			if offsets[i] == len(prompt) {
				if predict {
					selected = append(selected, len(tokens)-1)
					finished = append(finished, i)
				}
				remaining--
			}
		}
		var logits buffer
		var err error
		if len(selected) != 0 {
			logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, len(selected), d.v)
		}
		if err == nil {
			err = b.forward(tokens, states, logits, selected, spans, nil)
		}
		if err == nil && logits != nil {
			err = batchArgmax(logits, d.v, picks[:len(selected)])
		}
		if err != nil {
			b.invalidateRecurrent(len(prompts))
			return nil, err
		}
		for row, dst := range finished {
			result[dst] = picks[row]
		}
	}
	for i, prompt := range prompts {
		b.active[i].length += len(prompt)
	}
	return result, nil
}

// With verify set, the recurrent states stay as they are until foldRows
// names the accepted rows.
func (b *batchedMetalDecoder) prefillQwen35Chunk(tokens []int, slot, pos, logitRows int, logits, capture buffer, verify bool) error {
	d, rows := b.model, len(tokens)
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	host := d.batchEmbedHost(rows)
	if err := d.gatherEmbeddings(host, tokens); err != nil {
		return err
	}
	if err := d.dx.b.UploadF32(host); err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	features, err := d.modelRecorders(r)
	if err != nil {
		return err
	}
	native, ok := r.(qwen35BatchRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks Qwen3.5 slot prefill")
	}
	q := d.qwen35
	s, err := q.scratch(&d.ops, rows)
	if err != nil {
		return err
	}
	span := metalTokenSpan{slot: slot, pos: pos, rows: rows, verify: verify}
	batch, err := b.qwen35SpanBatch([]metalTokenSpan{span})
	if err != nil {
		return err
	}
	if err := b.recordFolds(r, native); err != nil {
		return err
	}
	kvOff := slot * d.maxLen * d.kvDim
	for i, layer := range d.blocks {
		if layer.dnet != nil {
			err = d.recordQwen35DeltaRows(r, native, batch.layerScratch(s, i), layer, rows, batch)
		} else {
			err = d.recordQwen35Attention(r, &features, s, layer, pos, rows, kvOff)
		}
		if err = firstErr(err, recordBarrier(r)); err != nil {
			return err
		}
		ffnRows := rows
		if i == len(d.blocks)-1 && capture == nil {
			if logitRows == 0 {
				return r.Finish()
			}
			ffnRows = logitRows
			if rows > logitRows {
				if err := firstErr(r.Blit(d.dx.b, (rows-logitRows)*d.d, d.dx.b, 0, logitRows*d.d), recordBarrier(r)); err != nil {
					return err
				}
			}
		}
		if err := firstErr(d.recordQwen35FFN(r, features.experts, layer, ffnRows, true), recordBarrier(r)); err != nil {
			return err
		}
	}
	if capture != nil {
		if err := r.Blit(d.dx.b, 0, capture, 0, rows*d.d); err != nil {
			return err
		}
		if logitRows == 0 {
			return r.Finish()
		}
		if rows > logitRows {
			if err := firstErr(r.Blit(d.dx.b, (rows-logitRows)*d.d, d.dx.b, 0, logitRows*d.d), recordBarrier(r)); err != nil {
				return err
			}
		}
	}
	if err := firstErr(d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, logitRows),
		recordBarrier(r), d.recordLogits(r, logits, logitRows)); err != nil {
		return err
	}
	return r.Finish()
}

// Build the history descriptors once for all recurrent layers.
func (b *batchedMetalDecoder) qwen35SpanBatch(spans []metalTokenSpan) (qwen35DeltaBatch, error) {
	batch := qwen35DeltaBatch{spans: spans}
	// Only the recurrent scan and history split at the sampling rows.
	// Keep the full spans for preparation and reuse both lists in every layer.
	if len(spans) > 1 && slices.ContainsFunc(spans, func(s metalTokenSpan) bool { return s.replay != nil }) {
		batch.prefix = make([][4]uint32, 0, len(spans))
		batch.tail = make([][4]uint32, len(spans))
		for i, s := range spans {
			// A live stream contributes only its decode row in the tail.
			if s.rows > 1 {
				fields := s.fields()
				fields[1]--
				batch.prefix = append(batch.prefix, fields)
			}
			batch.tail[i] = [4]uint32{uint32(s.start + s.rows - 1), 1, uint32(s.slot), uint32(s.pos + s.rows - 1)}
		}
	}
	q := b.model.qwen35
	if spans[0].verify {
		if err := b.folds.reserve(b.model); err != nil {
			return qwen35DeltaBatch{}, err
		}
		batch.records = b.folds.records
	}
	if q.taps <= 1 {
		return batch, nil
	}
	b.historySpans = slices.Grow(b.historySpans[:0], len(spans))
	longest, total := 0, 0
	fresh := false
	for _, span := range spans {
		b.historySpans = append(b.historySpans, span.fields())
		longest = max(longest, span.rows)
		total += span.rows
		fresh = fresh || span.pos == 0
	}
	batch.history = b.historySpans
	// Each inline Metal descriptor takes 16 bytes of the 4 KiB limit.
	// The preparation grid pads to the longest span, unlike the scan.
	batch.scanTogether = len(spans) > 1 && len(spans) <= 256
	batch.prepareTogether = batch.scanTogether && longest*len(spans) <= 2*total
	if fresh && !batch.prepareTogether {
		n := (q.taps - 1) * (2*q.keyHeads + q.valueHeads) * 128
		zero, err := b.prefillZero.ensure(&b.model.ops, n)
		if err != nil {
			return qwen35DeltaBatch{}, err
		}
		batch.zero = zero
	}
	return batch, nil
}

// A mixed batch starts with one token per decoding slot. The remaining
// rows belong to contiguous prompt spans, each with its own recurrent state.
type qwen35DeltaBatch struct {
	prepareTogether, scanTogether bool
	states                        []uint32 // (slot, position) pairs for the leading decode rows
	spans                         []metalTokenSpan
	zero                          buffer
	history                       [][4]uint32
	prefix, tail                  [][4]uint32
	records                       []qwen35Scratch // per layer, for a pass that verifies
}

// qwen35Replay writes each layer in the order used by recordQwen35StateCopy.
type qwen35Replay struct {
	idleSlot int // destination when data is nil
	rows     int
	data     buffer
	offset   int
}

// Split only the scan and convolution history at the replay boundary.
// The projections and attention still process the entire prompt tile.
// The caller passes a local batch copy so the next layer sees all rows.
func (q *qwen35Decoder) recordReplayPrefix(r recorder, gd qwen35BatchRecorder, s qwen35Scratch, n *deltaNetBlock, stride int, batch *qwen35DeltaBatch) error {
	prefix := batch.prefix
	if len(batch.spans) == 1 {
		span := batch.spans[0]
		prefix = [][4]uint32{{0, uint32(span.replay.rows), uint32(span.slot), uint32(span.pos)}}
	}
	state, history := q.checkpointSizes()
	if history > 0 {
		if err := gd.GatedDeltaHistory(s.qkv, n.history[0], q.taps-1, (2*q.keyHeads+q.valueHeads)*128, stride, prefix); err != nil {
			return err
		}
	}
	spans := batch.spans
	if len(spans) == 1 {
		span := spans[0]
		rows := span.replay.rows
		if err := gd.GatedDeltaSlot128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out,
			rows, q.keyHeads, q.valueHeads, span.slot, 0, span.pos == 0); err != nil {
			return err
		}
		tail := metalTokenSpan{start: rows, rows: span.rows - rows, slot: span.slot, pos: span.pos + rows}
		batch.spans = []metalTokenSpan{tail}
		if history > 0 {
			batch.history = [][4]uint32{tail.fields()}
		}
	} else {
		last := spans[len(spans)-1]
		if err := gd.GatedDeltaSpans128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out,
			last.start+last.rows, q.keyHeads, q.valueHeads, prefix); err != nil {
			return err
		}
		batch.history = batch.tail
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	for _, span := range spans {
		save := span.replay
		if save == nil {
			continue
		}
		if save.data == nil {
			if err := q.copyDeltaSlot(r, n, span.slot, save.idleSlot); err != nil {
				return err
			}
			continue
		}
		if err := r.Blit(n.state, span.slot*state, save.data, save.offset, state); err != nil {
			return err
		}
		if history > 0 {
			if err := r.Blit(n.history[0], span.slot*history, save.data, save.offset+state, history); err != nil {
				return err
			}
		}
		save.offset += state + history
	}
	return recordBarrier(r)
}

// Both partitions share the input and output projections for this layer.
func (d *Decoder) recordQwen35DeltaRows(r recorder, gd qwen35BatchRecorder, s qwen35Scratch, b block, rows int, batch qwen35DeltaBatch) error {
	q, n := d.qwen35, b.dnet
	z, qkvStride, gateStride, gateOffset, err := d.recordQwen35DeltaInputs(r, s, b, rows)
	if err != nil {
		return err
	}
	// Slots own disjoint rows and recurrent state. Prepare the whole batch
	// before updating any history, then advance all independent scans.
	if err := recordBarrier(r); err != nil {
		return err
	}
	count := len(batch.states) / 2
	if count != 0 {
		if err := gd.PrepareBatchedGatedDelta128(s.qkv, s.betaAlpha, n.filters, n.history[0], n.timeBias, n.rate,
			s.q, s.k, s.v, s.decay, s.beta, count, q.keyHeads, q.valueHeads, q.taps, qkvStride, batch.states); err != nil {
			return err
		}
	}
	if batch.prepareTogether {
		if err := gd.PrepareGatedDeltaSpans128(s.qkv, s.betaAlpha, n.filters, n.history[0], n.timeBias, n.rate,
			s.q, s.k, s.v, s.decay, s.beta, rows, q.keyHeads, q.valueHeads, q.taps, qkvStride, batch.history); err != nil {
			return err
		}
	} else {
		for _, span := range batch.spans {
			history, slot := n.history[0], span.slot
			if span.pos == 0 {
				history, slot = batch.zero, 0
			}
			if err := gd.PrepareGatedDeltaSlot128(s.qkv, s.betaAlpha, n.filters, history, n.timeBias, n.rate,
				s.q, s.k, s.v, s.decay, s.beta, span.rows, q.keyHeads, q.valueHeads, q.taps, qkvStride, slot, span.start); err != nil {
				return err
			}
		}
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	if batch.prefix != nil || len(batch.spans) == 1 && batch.spans[0].replay != nil {
		if err := q.recordReplayPrefix(r, gd, s, n, qkvStride, &batch); err != nil {
			return err
		}
	}
	if len(batch.history) > 0 && batch.records == nil {
		if err := gd.GatedDeltaHistory(s.qkv, n.history[0], q.taps-1, (2*q.keyHeads+q.valueHeads)*128, qkvStride, batch.history); err != nil {
			return err
		}
	}
	if count != 0 {
		if err := gd.BatchedGatedDelta128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out, count, q.keyHeads, q.valueHeads, batch.states); err != nil {
			return err
		}
	}
	if batch.records != nil {
		var spans [batchedLookupRows][4]uint32
		for i, s := range batch.spans {
			spans[i] = s.fields()
		}
		if err := gd.VerifyGatedDeltaSpans128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out, rows, q.keyHeads, q.valueHeads, spans[:len(batch.spans)]); err != nil {
			return err
		}
	} else if batch.scanTogether {
		if err := gd.GatedDeltaSpans128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out, rows, q.keyHeads, q.valueHeads, batch.history); err != nil {
			return err
		}
	} else {
		for _, span := range batch.spans {
			if err := gd.GatedDeltaSlot128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out,
				span.rows, q.keyHeads, q.valueHeads, span.slot, span.start, span.pos == 0); err != nil {
				return err
			}
		}
	}
	return firstErr(
		recordBarrier(r),
		d.recordQwen35DeltaGate(r, gd, s, n, z, rows, gateStride, gateOffset),
		recordBarrier(r),
		n.out.recordAdd(r, s.out, d.mo.b, d.dx.b, rows, d.d),
	)
}

// qwen35Batch describes a batch for the recurrent layers and returns the
// number of leading decode rows.
func (b *batchedMetalDecoder) qwen35Batch(rows int, states []uint32, spans []metalTokenSpan) (batch qwen35DeltaBatch, decodeRows int, err error) {
	decodeRows = rows
	if len(spans) > 0 {
		decodeRows = spans[0].start
		if batch, err = b.qwen35SpanBatch(spans); err != nil {
			return batch, 0, err
		}
	}
	if decodeRows > 0 {
		batch.states = b.deltaStates[:2*decodeRows]
		cacheWidth := uint32(b.model.maxLen * b.model.kvDim)
		if b.paged != nil {
			cacheWidth = 1
		}
		for i := range decodeRows {
			batch.states[2*i], batch.states[2*i+1] = states[2*i]/cacheWidth, states[2*i+1]
		}
	}
	return batch, decodeRows, nil
}

const shortMLX4ExpertRows = 24

// Short cache batches and fresh standalone prompts can group just
// the routed experts from 24 rows.
// Only the paired FP32 dense path needs 32 rows from each prompt.
func mlx4PromptGrouping(rows int, spans []metalTokenSpan, pagedPrompt bool) (grouped, fp32 bool) {
	if len(spans) == 0 || spans[0].start != 0 || rows > maxMLX4PromptRows {
		return false, false
	}
	if rows < groupedExpertRows {
		return pagedPrompt && rows >= shortMLX4ExpertRows, false
	}
	if len(spans) == 1 {
		return true, true
	}
	if !pagedPrompt {
		return false, false
	}
	return true, len(spans) == 2 && min(spans[0].rows, spans[1].rows) >= groupedExpertRows
}

// A single prompt still runs every row through the routed layers before
// the last, including when the scan starts at a cached position.
func (b *batchedMetalDecoder) groupPromptSample(rows int, span metalTokenSpan, selected []int) bool {
	if rows < shortMLX4ExpertRows || rows > b.sampleRowLimit || span.verify ||
		len(selected) != 1 || selected[0] != rows-1 || b.mtp != nil || len(b.control) != 0 {
		return false
	}
	seq := b.slots[span.slot]
	return seq != nil && len(seq.media) == 0
}

func (b *batchedMetalDecoder) recordQwen35Layers(r recorder, attention metalBatchAttention, rows int, states []uint32, spans []metalTokenSpan, selected []int, cacheOnly bool) error {
	d := b.model
	features, err := d.modelRecorders(r)
	if err != nil {
		return err
	}
	s, err := d.qwen35.scratch(&d.ops, rows)
	if err != nil {
		return err
	}
	native, ok := r.(qwen35BatchRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks Qwen3.5 batch operations")
	}
	batch, decodeRows, err := b.qwen35Batch(rows, states, spans)
	if err != nil {
		return err
	}
	if b.rowAngles, err = b.mediaAngles(states); err != nil {
		return err
	}
	if err := b.recordFolds(r, native); err != nil {
		return err
	}
	singlePrompt := decodeRows == 0 && len(spans) == 1
	if d.qwen35.mlx4Experts {
		pagedPrompt := b.paged != nil && (cacheOnly || singlePrompt && b.groupPromptSample(rows, spans[0], selected))
		grouped, fp32 := mlx4PromptGrouping(rows, spans, pagedPrompt)
		switch {
		case fp32:
			if group, ok := r.(groupedPrefillRecorder); ok {
				group.SetGroupedExpertPrefill(true)
				defer group.SetGroupedExpertPrefill(false)
			}
		case grouped:
			if experts, ok := r.(interface{ SetGroupedExpertsOnly(bool) }); ok {
				experts.SetGroupedExpertsOnly(true)
				defer experts.SetGroupedExpertsOnly(false)
			}
		}
	}
	for i := range d.blocks {
		if cacheOnly && i == len(d.blocks)-1 && d.blocks[i].dnet == nil && b.paged != nil {
			if appendKV, ok := b.paged.appender(r); ok {
				return b.recordPagedQwen35KV(r, appendKV, i, rows, states)
			}
		}
		layer := d.blocks[i]
		var err error
		if layer.dnet != nil {
			err = d.recordQwen35DeltaRows(r, native, batch.layerScratch(s, i), layer, rows, batch)
		} else if b.paged != nil {
			// Mixed steps append KV for every row, but only the leading
			// decode rows need the final attention and output projection.
			outputRows := rows
			if i == len(d.blocks)-1 && len(selected) > 0 && leadingRows(selected) {
				outputRows = len(selected)
			}
			err = b.recordPagedQwen35Attention(r, s, layer, i, outputRows, states, len(spans) > 0)
		} else if len(spans) > 0 && rows > batchedLookupRows {
			err = d.recordQwen35SpanAttention(r, native, s, layer, rows, spans)
		} else {
			err = d.recordBatchedQwen35Attention(r, attention, s, layer, rows, states)
		}
		if err != nil {
			return err
		}
		ffnRows := rows
		if i == len(d.blocks)-1 {
			if cacheOnly {
				break
			}
			if selected != nil {
				ffnRows = len(selected)
				if err := d.packQwen35OutputRows(r, selected); err != nil {
					return err
				}
			}
		}
		if err := firstErr(recordBarrier(r), d.recordQwen35FFN(r, features.experts, layer, ffnRows, singlePrompt), recordBarrier(r),
			b.recordControl(r, i, ffnRows)); err != nil {
			return err
		}
	}
	return nil
}

func (d *Decoder) packQwen35OutputRows(r recorder, selected []int) error {
	if leadingRows(selected) {
		return nil
	}
	for i, row := range selected {
		if err := r.Blit(d.dx.b, row*d.d, d.mo.b, i*d.d, d.d); err != nil {
			return err
		}
	}
	return r.Blit(d.mo.b, 0, d.dx.b, 0, len(selected)*d.d)
}

func (d *Decoder) recordQwen35SpanAttention(r recorder, native qwen35SlotRecorder, s qwen35Scratch, b block, rows int, spans []metalTokenSpan) error {
	if err := d.recordQwen35AttentionInputs(r, s, b, rows); err != nil {
		return err
	}
	for _, span := range spans {
		base := span.slot * d.maxLen * d.kvDim
		src := span.start * d.kvDim
		if err := firstErr(
			d.recordSeparateRotary(r, b, span.start, span.rows, span.pos),
			d.recordKVPairBlit(r, d.k.b, src, d.v_.b, src, b.kC, b.vC, base+span.pos*d.kvDim, span.rows*d.kvDim),
			recordBarrier(r),
			native.MHAF16KVSlot(d.q.b, b.kC, b.vC, d.attn.b, span.start, base, span.rows, span.pos+span.rows, d.h, d.kvH, d.dk, d.scale),
		); err != nil {
			return err
		}
	}
	return d.recordQwen35AttentionOutput(r, s, b, rows)
}

func (b *batchedMetalDecoder) recordPagedQwen35KV(r recorder, appendKV metalPagedAppend, index, rows int, states []uint32) error {
	d := b.model
	layer := &d.blocks[index]
	if err := firstErr(
		d.recordQwen35MixerNorm(r, *layer, rows),
		recordBarrier(r),
		layer.wk.record(r, d.xn.b, d.k.b, rows),
		layer.wv.record(r, d.xn.b, d.v_.b, rows),
		recordBarrier(r),
		r.RMSNorm(d.k.b, layer.kN, d.k.b, rows*d.kvH, d.dk, layer.kNEps),
		recordBarrier(r),
	); err != nil {
		return err
	}
	// The queries have no reader here.
	frequencies, err := b.recordMediaRotary(r, rows)
	if err != nil {
		return err
	}
	return firstErr(
		appendKV(d.k.b, d.v_.b, frequencies, b.paged.table, b.paged.slabs[index], states,
			d.kvH, d.dk, d.rotaryDim, d.kvDim, 0, 0, b.paged.stride, d.posDiv, 1, layer.ropeInterleaved),
	)
}

func (b *batchedMetalDecoder) recordPagedQwen35Attention(r recorder, s qwen35Scratch, layer block, index, outputRows int, states []uint32, tiledPrefill bool) error {
	d := b.model
	paged, err := b.paged.attention(r)
	if err != nil {
		return err
	}
	if err := d.recordQwen35AttentionInputs(r, s, layer, len(states)/2); err != nil {
		return err
	}
	if err := recordBarrier(r); err != nil {
		return err
	}
	frequencies, err := b.recordMediaRotary(r, len(states)/2)
	if err != nil {
		return err
	}
	if err := firstErr(
		paged(d.q.b, d.k.b, d.v_.b, frequencies, d.attn.b, b.paged.table, b.paged.slabs[index], states,
			outputRows, d.h, d.kvH, d.dk, d.rotaryDim, d.qDim, d.kvDim, 0, 0, b.paged.stride, 0, d.posDiv, d.scale, 1, layer.ropeInterleaved, tiledPrefill),
	); err != nil {
		return err
	}
	return d.recordQwen35AttentionOutput(r, s, layer, outputRows)
}

func (d *Decoder) recordBatchedQwen35Attention(r recorder, attention metalBatchAttention, s qwen35Scratch, b block, rows int, states []uint32) error {
	if err := d.recordQwen35AttentionInputs(r, s, b, rows); err != nil {
		return err
	}
	if err := firstErr(
		recordBarrier(r),
		attention.RecordBatchedAttentionF16KV(d.q.b, d.k.b, d.v_.b, d.dinv.b, b.kC, b.vC, d.attn.b, states,
			d.h, d.kvH, d.dk, d.rotaryDim, d.qDim, d.kvDim, 0, 0, 0, d.posDiv, d.scale, 1, b.ropeInterleaved, false),
	); err != nil {
		return err
	}
	return d.recordQwen35AttentionOutput(r, s, b, rows)
}
