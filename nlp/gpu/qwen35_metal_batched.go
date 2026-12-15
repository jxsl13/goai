package gpu

import "fmt"

type batchedGatedDeltaRecorder interface {
	gatedDeltaRecorder
	PrepareBatchedGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer,
		rows, keyHeads, valueHeads, taps, qkvStride int, states []uint32) error
	BatchedGatedDelta128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads int, states []uint32) error
}

type qwen35SlotRecorder interface {
	gatedDeltaRecorder
	PrepareGatedDeltaSlot128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer,
		rows, keyHeads, valueHeads, taps, qkvStride, slot, start int) error
	GatedDeltaSlot128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads, slot, start int) error
	MHAF16KVSlot(q, k, v, out buffer, row, kvOff, sq, sk, heads, kvHeads, dk int, scale float32) error
}

// Each slot gets a contiguous prompt chunk so projections reuse their weights
// and the gated delta scan can advance all rows in a single dispatch per layer.
func (b *batchedMetalDecoder) prefillQwen35(prompts [][]int32, predict bool) ([]int32, error) {
	if b.paged != nil || len(prompts) > 1 && b.mtp == nil {
		return b.prefillQwen35Batch(prompts, predict)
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
				capture, err = b.mtp.capture.ensure(d.ops.newBuffer, len(tokens)*d.d)
			}
			pos := seq.length + start
			if err == nil {
				err = b.prefillQwen35Chunk(tokens, seq.slot, pos, logitRows, d.logits.b, capture)
			}
			if err == nil && capture != nil {
				err = b.mtp.prefill(seq, tokens, pos, capture)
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
	tokens := make([]int, 0, qwen35BatchPrefillRows)
	states := make([]uint32, 0, 2*qwen35BatchPrefillRows)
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

func (b *batchedMetalDecoder) prefillQwen35Chunk(tokens []int, slot, pos, logitRows int, logits, capture buffer) error {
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
	native, ok := r.(qwen35SlotRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks Qwen3.5 slot prefill")
	}
	q := d.qwen35
	s, err := q.scratch(d.ops.newBuffer, rows)
	if err != nil {
		return err
	}
	span := metalTokenSpan{slot: slot, pos: pos, rows: rows}
	zero, historyTemp, err := b.qwen35SpanScratch([]metalTokenSpan{span})
	if err != nil {
		return err
	}
	kvOff := slot * d.maxLen * d.kvDim
	for i, layer := range d.blocks {
		if layer.dnet != nil {
			err = d.recordQwen35SlotDelta(r, native, s, layer, []metalTokenSpan{span}, zero, historyTemp)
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
		if err := firstErr(d.recordFFNSublayer(r, features.experts, layer, ffnRows), recordBarrier(r)); err != nil {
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

// qwen35SpanScratch is shared by the recurrent spans of one forward.
// Calls write the short convolution window to scratch before merging it back.
func (b *batchedMetalDecoder) qwen35SpanScratch(spans []metalTokenSpan) (zero, temp buffer, err error) {
	d, q := b.model, b.model.qwen35
	keep, width := q.taps-1, (2*q.keyHeads+q.valueHeads)*128
	var fresh, short bool
	for _, span := range spans {
		fresh = fresh || span.pos == 0
		short = short || span.pos > 0 && span.rows < keep
	}
	if fresh {
		zero, err = b.prefillZero.ensure(d.ops.newBuffer, max(q.valueHeads*128*128, keep*width))
		if err != nil {
			return nil, nil, err
		}
	}
	if short {
		temp, err = b.prefillHistory.ensure(d.ops.newBuffer, keep*width)
	}
	return zero, temp, err
}

func (d *Decoder) recordQwen35SlotDelta(r recorder, gd qwen35SlotRecorder, s qwen35Scratch, b block, spans []metalTokenSpan, zero, temp buffer) error {
	q, n := d.qwen35, b.dnet
	last := spans[len(spans)-1]
	rows := last.start + last.rows
	z, qkvStride, gateStride, gateOffset, err := d.recordQwen35DeltaInputs(r, s, b, rows)
	if err != nil {
		return err
	}
	for _, span := range spans {
		if err := d.recordQwen35DeltaSpan(r, gd, s, n, span, qkvStride, zero, temp); err != nil {
			return err
		}
	}
	return firstErr(
		recordBarrier(r),
		gd.GatedDeltaOutputSiLU128(s.out, z, n.norm, s.out, rows, q.valueHeads, gateStride, gateOffset, d.eps),
		recordBarrier(r),
		n.out.recordAdd(r, s.out, d.mo.b, d.dx.b, rows, d.d),
	)
}

func (d *Decoder) recordQwen35DeltaSpan(r recorder, gd qwen35SlotRecorder, s qwen35Scratch, n *deltaNetBlock, span metalTokenSpan, qkvStride int, zero, temp buffer) error {
	q := d.qwen35
	keep, width := q.taps-1, (2*q.keyHeads+q.valueHeads)*128
	historyOff := span.slot * keep * width
	history, historySlot, readOff := n.history[0], span.slot, historyOff
	if span.pos == 0 {
		size := q.valueHeads * 128 * 128
		if err := r.Blit(zero, 0, n.state, span.slot*size, size); err != nil {
			return err
		}
		history, historySlot, readOff = zero, 0, 0
	}
	if err := firstErr(recordBarrier(r),
		gd.PrepareGatedDeltaSlot128(s.qkv, s.betaAlpha, n.filters, history, n.timeBias, n.rate,
			s.q, s.k, s.v, s.decay, s.beta, span.rows, q.keyHeads, q.valueHeads, q.taps, qkvStride, historySlot, span.start)); err != nil {
		return err
	}
	if keep > 0 {
		if err := recordBarrier(r); err != nil {
			return err
		}
		write, writeOff := n.history[0], historyOff
		overlap := span.pos > 0 && span.rows < keep
		if overlap {
			write, writeOff = temp, 0
		}
		if err := recordQwen35History(r, s.qkv, history, write, span.rows, keep, width, qkvStride, span.start, readOff, writeOff); err != nil {
			return err
		}
		if overlap {
			if err := firstErr(recordBarrier(r), r.Blit(temp, 0, n.history[0], historyOff, keep*width)); err != nil {
				return err
			}
		}
	}
	return firstErr(recordBarrier(r),
		gd.GatedDeltaSlot128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out,
			span.rows, q.keyHeads, q.valueHeads, span.slot, span.start),
	)
}

func (b *batchedMetalDecoder) recordQwen35Layers(r recorder, attention metalBatchAttention, rows int, states []uint32, spans []metalTokenSpan, selected []int, cacheOnly bool) error {
	d := b.model
	features, err := d.modelRecorders(r)
	if err != nil {
		return err
	}
	s, err := d.qwen35.scratch(d.ops.newBuffer, rows)
	if err != nil {
		return err
	}
	var (
		deltaStates []uint32
		delta       batchedGatedDeltaRecorder
		grouped     qwen35SlotRecorder
		zero, temp  buffer
	)
	if len(spans) == 0 {
		var ok bool
		delta, ok = r.(batchedGatedDeltaRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu: Metal recorder lacks batched gated delta")
		}
		deltaStates = b.deltaStates[:len(states)]
		cacheWidth := uint32(d.maxLen * d.kvDim)
		if b.paged != nil {
			cacheWidth = 1
		}
		for i := range rows {
			deltaStates[2*i], deltaStates[2*i+1] = states[2*i]/cacheWidth, states[2*i+1]
		}
	} else {
		var ok bool
		grouped, ok = r.(qwen35SlotRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu: Metal recorder lacks slot-aware gated delta")
		}
		zero, temp, err = b.qwen35SpanScratch(spans)
		if err != nil {
			return err
		}
	}
	for i := range d.blocks {
		if cacheOnly && i == len(d.blocks)-1 && d.blocks[i].dnet == nil && b.paged != nil {
			if appendKV, ok := r.(metalPagedKVAppender); ok {
				return b.recordPagedQwen35KV(r, appendKV, i, rows, states)
			}
		}
		layer := d.blocks[i]
		var err error
		if layer.dnet != nil && len(spans) != 0 {
			err = d.recordQwen35SlotDelta(r, grouped, s, layer, spans, zero, temp)
		} else if layer.dnet != nil {
			err = d.recordBatchedQwen35Delta(r, delta, s, layer, rows, deltaStates)
		} else if b.paged != nil {
			err = b.recordPagedQwen35Attention(r, s, layer, i, rows, states, grouped != nil)
		} else if grouped != nil && rows > batchedLookupRows {
			err = d.recordQwen35SpanAttention(r, grouped, s, layer, rows, spans)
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
		if err := firstErr(recordBarrier(r), d.recordFFNSublayer(r, features.experts, layer, ffnRows), recordBarrier(r)); err != nil {
			return err
		}
	}
	return nil
}

func (d *Decoder) packQwen35OutputRows(r recorder, selected []int) error {
	needCopy := false
	for i, row := range selected {
		if i != row {
			needCopy = true
			break
		}
	}
	if !needCopy {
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

func (d *Decoder) recordBatchedQwen35Delta(r recorder, gd batchedGatedDeltaRecorder, s qwen35Scratch, b block, rows int, states []uint32) error {
	q, n := d.qwen35, b.dnet
	z, qkvStride, gateStride, gateOffset, err := d.recordQwen35DeltaInputs(r, s, b, rows)
	if err != nil {
		return err
	}
	return firstErr(
		recordBarrier(r),
		gd.PrepareBatchedGatedDelta128(s.qkv, s.betaAlpha, n.filters, n.history[0], n.timeBias, n.rate,
			s.q, s.k, s.v, s.decay, s.beta, rows, q.keyHeads, q.valueHeads, q.taps, qkvStride, states),
		recordBarrier(r),
		gd.BatchedGatedDelta128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out, rows, q.keyHeads, q.valueHeads, states),
		recordBarrier(r),
		gd.GatedDeltaOutputSiLU128(s.out, z, n.norm, s.out, rows, q.valueHeads, gateStride, gateOffset, d.eps),
		recordBarrier(r),
		n.out.recordAdd(r, s.out, d.mo.b, d.dx.b, rows, d.d),
	)
}

type metalPagedKVAppender interface {
	RecordPagedKVF16(k, v, inv, table buffer, slabs []buffer, states []uint32,
		kvHeads, dk, rotaryDim, tableStride int, posDiv float32, interleaved bool) error
}

func (b *batchedMetalDecoder) recordPagedQwen35KV(r recorder, appendKV metalPagedKVAppender, index, rows int, states []uint32) error {
	d := b.model
	layer := &d.blocks[index]
	return firstErr(
		d.recordAttnNorm(r, *layer, rows),
		recordBarrier(r),
		layer.wk.record(r, d.xn.b, d.k.b, rows),
		layer.wv.record(r, d.xn.b, d.v_.b, rows),
		recordBarrier(r),
		r.RMSNorm(d.k.b, layer.kN, d.k.b, rows*d.kvH, d.dk, layer.kNEps),
		recordBarrier(r),
		appendKV.RecordPagedKVF16(d.k.b, d.v_.b, d.dinv.b, b.paged.table, b.paged.slabs[index], states,
			d.kvH, d.dk, d.rotaryDim, b.paged.stride, d.posDiv, layer.ropeInterleaved),
	)
}

func (b *batchedMetalDecoder) recordPagedQwen35Attention(r recorder, s qwen35Scratch, layer block, index, rows int, states []uint32, tiledPrefill bool) error {
	d := b.model
	paged, ok := r.(metalPagedAttention)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks paged binary16 attention")
	}
	if err := d.recordQwen35AttentionInputs(r, s, layer, rows); err != nil {
		return err
	}
	if err := firstErr(
		recordBarrier(r),
		paged.RecordPagedAttentionF16KV(d.q.b, d.k.b, d.v_.b, d.dinv.b, d.attn.b, b.paged.table, b.paged.slabs[index], states,
			d.h, d.kvH, d.dk, d.rotaryDim, d.qDim, d.kvDim, 0, 0, b.paged.stride, 0, d.posDiv, d.scale, 1, layer.ropeInterleaved, tiledPrefill),
	); err != nil {
		return err
	}
	return d.recordQwen35AttentionOutput(r, s, layer, rows)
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

func (d *Decoder) recordQwen35AttentionOutput(r recorder, s qwen35Scratch, b block, rows int) error {
	return firstErr(
		r.Unary(s.gate, s.gate, unarySigmoid),
		recordBarrier(r),
		d.binElem(r, d.attn.b, s.gate, d.attn.b, binaryMul, rows, d.qDim),
		recordBarrier(r),
		d.recordOProj(r, b, rows),
	)
}
