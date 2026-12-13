package gpu

import "fmt"

type batchedGatedDeltaRecorder interface {
	gatedDeltaRecorder
	PrepareBatchedGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer,
		rows, keyHeads, valueHeads, taps, qkvStride int, states []uint32) error
	BatchedGatedDelta128(q, k, v, decay, beta, state, out buffer, rows, keyHeads, valueHeads int, states []uint32) error
}

// Recurrent layers consume at most one token per slot each pass. Batch each
// prompt column and project logits only for the rows that finish in it.
func (b *batchedMetalDecoder) prefillQwen35(prompts [][]int32) ([]int32, error) {
	d := b.model
	longest := 0
	for _, prompt := range prompts {
		longest = max(longest, len(prompt))
	}
	result := make([]int32, len(prompts))
	selected := make([]int, 0, len(prompts))
	finished := make([]int, 0, len(prompts))
	argmax := make([]int32, len(prompts))
	started := false
	for offset := 0; offset < longest; offset++ {
		rows := 0
		selected, finished = selected[:0], finished[:0]
		for i, prompt := range prompts {
			if offset >= len(prompt) {
				continue
			}
			seq := b.active[i]
			b.tokens[rows] = int(prompt[offset])
			b.states[2*rows], b.states[2*rows+1] = uint32(seq.slot*d.maxLen*d.kvDim), uint32(seq.length+offset)
			if offset+1 == len(prompt) {
				selected = append(selected, rows)
				finished = append(finished, i)
			}
			rows++
		}
		var logits buffer
		if len(selected) != 0 {
			var err error
			logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, len(selected), d.v)
			if err != nil {
				if started {
					b.invalidateRecurrent(len(prompts))
				}
				return nil, err
			}
		}
		started = true
		if err := b.forward(b.tokens[:rows], b.states[:2*rows], logits, selected); err != nil {
			b.invalidateRecurrent(len(prompts))
			return nil, err
		}
		if len(selected) != 0 {
			if err := batchArgmax(logits, d.v, argmax[:len(selected)]); err != nil {
				b.invalidateRecurrent(len(prompts))
				return nil, err
			}
			for row, dst := range finished {
				result[dst] = argmax[row]
			}
		}
	}
	for i, prompt := range prompts {
		b.active[i].length += len(prompt)
	}
	return result, nil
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
