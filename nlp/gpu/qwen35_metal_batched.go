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
		rows, keyHeads, valueHeads, taps, qkvStride, slot int) error
	GatedDeltaSlot128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads, slot int) error
	MHAF16KVSlot(q, k, v, out buffer, kvOff, sq, sk, heads, kvHeads, dk int, scale float32) error
}

// Each slot gets a contiguous prompt chunk so projections reuse their weights
// and the gated delta scan can advance all rows in a single dispatch per layer.
func (b *batchedMetalDecoder) prefillQwen35(prompts [][]int32) ([]int32, error) {
	d := b.model
	q := d.qwen35
	result := make([]int32, len(prompts))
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
			if end == len(prompt) {
				logitRows = 1
			}
			err := b.prefillQwen35Chunk(tokens, seq.slot, seq.length+start, logitRows, d.logits.b)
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

func (b *batchedMetalDecoder) prefillQwen35Chunk(tokens []int, slot, pos, logitRows int, logits buffer) error {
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
	keep, width := q.taps-1, (2*q.keyHeads+q.valueHeads)*128
	var zero, historyTemp buffer
	if pos == 0 {
		zero, err = b.prefillZero.ensure(d.ops.newBuffer, max(q.valueHeads*128*128, keep*width))
		if err != nil {
			return err
		}
	} else if rows < keep {
		historyTemp, err = b.prefillHistory.ensure(d.ops.newBuffer, keep*width)
		if err != nil {
			return err
		}
	}
	kvOff := slot * d.maxLen * d.kvDim
	for i, layer := range d.blocks {
		if layer.dnet != nil {
			err = d.recordQwen35SlotDelta(r, native, s, layer, slot, rows, zero, historyTemp)
		} else {
			err = d.recordQwen35Attention(r, &features, s, layer, pos, rows, kvOff)
		}
		if err = firstErr(err, recordBarrier(r)); err != nil {
			return err
		}
		ffnRows := rows
		if i == len(d.blocks)-1 {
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
	if err := firstErr(d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, logitRows),
		recordBarrier(r), d.recordLogits(r, logits, logitRows)); err != nil {
		return err
	}
	return r.Finish()
}

func (d *Decoder) recordQwen35SlotDelta(r recorder, gd qwen35SlotRecorder, s qwen35Scratch, b block, slot, rows int, zero, temp buffer) error {
	q, n := d.qwen35, b.dnet
	keep, width := q.taps-1, (2*q.keyHeads+q.valueHeads)*128
	historyOff := slot * keep * width
	history, historySlot, readOff := n.history[0], slot, historyOff
	if zero != nil {
		size := q.valueHeads * 128 * 128
		if err := r.Blit(zero, 0, n.state, slot*size, size); err != nil {
			return err
		}
		history, historySlot, readOff = zero, 0, 0
	}
	z, qkvStride, gateStride, gateOffset, err := d.recordQwen35DeltaInputs(r, s, b, rows)
	if err = firstErr(err, recordBarrier(r),
		gd.PrepareGatedDeltaSlot128(s.qkv, s.betaAlpha, n.filters, history, n.timeBias, n.rate,
			s.q, s.k, s.v, s.decay, s.beta, rows, q.keyHeads, q.valueHeads, q.taps, qkvStride, historySlot)); err != nil {
		return err
	}
	if keep > 0 {
		if err := recordBarrier(r); err != nil {
			return err
		}
		write, writeOff := n.history[0], historyOff
		if temp != nil {
			write, writeOff = temp, 0
		}
		if err := recordQwen35History(r, s.qkv, history, write, rows, keep, width, qkvStride, 0, readOff, writeOff); err != nil {
			return err
		}
		if temp != nil {
			if err := firstErr(recordBarrier(r), r.Blit(temp, 0, n.history[0], historyOff, keep*width)); err != nil {
				return err
			}
		}
	}
	return firstErr(
		recordBarrier(r),
		gd.GatedDeltaSlot128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out, rows, q.keyHeads, q.valueHeads, slot),
		recordBarrier(r),
		gd.GatedDeltaOutputSiLU128(s.out, z, n.norm, s.out, rows, q.valueHeads, gateStride, gateOffset, d.eps),
		recordBarrier(r),
		n.out.recordAdd(r, s.out, d.mo.b, d.dx.b, rows, d.d),
	)
}

func (b *batchedMetalDecoder) recordQwen35Layers(r recorder, attention metalBatchAttention, rows int, states []uint32) error {
	d := b.model
	features, err := d.modelRecorders(r)
	if err != nil {
		return err
	}
	delta, ok := r.(batchedGatedDeltaRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks batched gated delta")
	}
	s, err := d.qwen35.scratch(d.ops.newBuffer, rows)
	if err != nil {
		return err
	}
	deltaStates := b.deltaStates[:len(states)]
	cacheWidth := uint32(d.maxLen * d.kvDim)
	for i := range rows {
		deltaStates[2*i], deltaStates[2*i+1] = states[2*i]/cacheWidth, states[2*i+1]
	}
	for _, layer := range d.blocks {
		var err error
		if layer.dnet != nil {
			err = d.recordBatchedQwen35Delta(r, delta, s, layer, rows, deltaStates)
		} else {
			err = d.recordBatchedQwen35Attention(r, attention, s, layer, rows, states)
		}
		if err != nil {
			return err
		}
		if err := firstErr(recordBarrier(r), d.recordFFNSublayer(r, features.experts, layer, rows), recordBarrier(r)); err != nil {
			return err
		}
	}
	return nil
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

func (d *Decoder) recordBatchedQwen35Attention(r recorder, attention metalBatchAttention, s qwen35Scratch, b block, rows int, states []uint32) error {
	if err := d.recordQwen35AttentionInputs(r, s, b, rows); err != nil {
		return err
	}
	return firstErr(
		recordBarrier(r),
		attention.RecordBatchedAttentionF16KV(d.q.b, d.k.b, d.v_.b, d.dinv.b, b.kC, b.vC, d.attn.b, states,
			d.h, d.kvH, d.dk, d.rotaryDim, d.qDim, d.kvDim, 0, 0, d.posDiv, d.scale, b.ropeInterleaved),
		r.Unary(s.gate, s.gate, unarySigmoid),
		recordBarrier(r),
		d.binElem(r, d.attn.b, s.gate, d.attn.b, binaryMul, rows, d.qDim),
		recordBarrier(r),
		d.recordOProj(r, b, rows),
	)
}
