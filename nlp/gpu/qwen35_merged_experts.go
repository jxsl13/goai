package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// mergedExpertBuffers hold what the experts read and write, for the rows of
// all merged chunks.
type mergedExpertBuffers struct{ residual, normed, routes growBuffer }

func (m *mergedExpertBuffers) release() {
	m.residual.release()
	m.normed.release()
	m.routes.release()
}

// mergedExpertRowBytes is the storage per row of mergedExpertBuffers, of the
// embeddings gathered on the host, and of the recorder's expert activations.
func mergedExpertRowBytes(dim, hidden, experts, topK int) int64 {
	return 4 * (3*int64(dim) + int64(experts) + int64(topK)*(int64(dim)+int64(hidden)+8))
}

// Metal multiplies the experts of a pass in groups from groupedExpertRows
// rows and from groupedExpertLoad selections per expert on average. Some
// models need fewer. The grouped products round differently.
const (
	groupedExpertRows = 32
	groupedExpertLoad = 8
)

// canMergeExperts reports whether seq can use prefillMergedExperts. A chunk
// must be large enough for grouped products of its own, or the merged pass
// would not round like separate chunks.
func (b *batchedMetalDecoder) canMergeExperts(sequence gpudecode.BatchSequence, chunk int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	d := b.model
	seq, ok := sequence.(*metalBatchSequence)
	if !ok || seq.mtp != nil || seq.media != nil || b.paged == nil || b.mtp != nil || b.lora != nil || len(b.control) != 0 ||
		d == nil || d.qwen35 == nil || d.qwen35.qwen4 != nil || d.hostExperts != nil || chunk > d.qwen35.prefillRows ||
		d.qwen35.groupedExpertPrefill && chunk > 64 && chunk < 128 ||
		chunk < groupedExpertRows || chunk*d.topK < groupedExpertLoad*d.nExperts {
		return false
	}
	for i := range d.blocks {
		layer := &d.blocks[i]
		if d.expertStream != nil {
			bank, ok := layer.moeBank.(interface{ GroupsExpertRows(rows, topK int) bool })
			if !ok || !bank.GroupsExpertRows(chunk, d.topK) {
				return false
			}
		}
		if layer.moeBank == nil || layer.hostMoE != nil || layer.routerBias != nil || layer.expertBias[0] != nil {
			return false
		}
	}
	return true
}

// prefillMergedExperts appends complete chunks of one prompt in a single
// pass without scoring them. An expert's weights are read once for the rows of
// all chunks. Everything else runs chunk by chunk with the buffers and shapes
// of an ordinary pass, because the width of a product decides its rounding,
// and rounding can change which experts a token selects.
func (b *batchedMetalDecoder) prefillMergedExperts(sequence gpudecode.BatchSequence, prompt []int32, chunk int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.selectSequences([]gpudecode.BatchSequence{sequence}, 1); err != nil {
		return err
	}
	d, seq := b.model, b.active[0]
	if chunk < 1 || len(prompt) == 0 || len(prompt)%chunk != 0 || len(prompt) > d.maxLen-seq.length {
		return fmt.Errorf("nlp/gpu: invalid merged prefill of %d rows in chunks of %d", len(prompt), chunk)
	}
	tokens, states := b.promptInputs(len(prompt))
	base := b.cacheBase(seq)
	for i, token := range prompt {
		if token < 0 || int(token) >= d.v {
			return fmt.Errorf("nlp/gpu: Metal prefill token outside vocabulary at row %d", i)
		}
		tokens = append(tokens, int(token))
		states = append(states, base, uint32(seq.length+i))
	}
	b.paged.ends[0] = seq.length + len(prompt)
	if err := b.reservePaged(1); err != nil {
		return err
	}
	if err := b.forwardMergedExperts(tokens, states, seq, chunk); err != nil {
		b.invalidateRecurrent(1)
		return err
	}
	seq.length += len(prompt)
	return nil
}

func (b *batchedMetalDecoder) forwardMergedExperts(tokens []int, states []uint32, seq *metalBatchSequence, chunk int) error {
	b.dropNextDecode()
	if err := b.settleFolds(); err != nil {
		return err
	}
	d, rows := b.model, len(tokens)
	narrow, err := d.scratchForRows(chunk)
	if err != nil {
		return err
	}
	old := d.selectScratch(narrow)
	defer d.selectScratch(old)
	width := d.d
	merged := &b.merged
	residual, err := merged.residual.ensure(&d.ops, rows*width)
	if err != nil {
		return err
	}
	normed, err := merged.normed.ensure(&d.ops, rows*width)
	if err != nil {
		return err
	}
	routes, err := merged.routes.ensure(&d.ops, rows*d.nExperts)
	if err != nil {
		return err
	}
	if err := b.uploadInputsTo(tokens, states, residual); err != nil {
		return err
	}
	s, err := d.qwen35.scratch(&d.ops, chunk)
	if err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	native, ok := r.(qwen35BatchRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks Qwen3.5 batch operations")
	}
	experts, ok := r.(gpudecode.MoERecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "resident MoE")
	}
	appendKV, ok := b.paged.appender(r)
	if !ok {
		return missingRecorderFeature(d.ops.name, "paged KV append")
	}
	b.rowAngles = nil // canMergeExperts excludes media
	last := len(d.blocks) - 1
	for i, layer := range d.blocks {
		for at := 0; at < rows; at += chunk {
			part := metalTokenSpan{rows: chunk, slot: seq.slot, pos: seq.length + at}
			if err := r.Blit(residual, at*width, d.dx.b, 0, chunk*width); err != nil {
				return err
			}
			if i > 0 {
				// The shared expert adds to the residual after the routed ones.
				if err := firstErr(
					r.Blit(normed, at*width, d.xn2.b, 0, chunk*width),
					recordBarrier(r),
					d.recordSharedExpert(r, d.blocks[i-1], d.xn2.b, chunk),
				); err != nil {
					return err
				}
			}
			if err := recordBarrier(r); err != nil {
				return err
			}
			rowStates := states[2*at : 2*(at+chunk)]
			if layer.dnet == nil && i == last {
				if err := firstErr(b.recordPagedQwen35KV(r, appendKV, i, chunk, rowStates), recordBarrier(r)); err != nil {
					return err
				}
				continue
			}
			if layer.dnet != nil {
				batch, err := b.qwen35SpanBatch([]metalTokenSpan{part})
				if err != nil {
					return err
				}
				if err := d.recordQwen35DeltaRows(r, native, s, layer, chunk, batch); err != nil {
					return err
				}
			} else if err := b.recordPagedQwen35Attention(r, s, layer, i, chunk, rowStates, true); err != nil {
				return err
			}
			if err := recordBarrier(r); err != nil {
				return err
			}
			if i == last {
				continue
			}
			if err := firstErr(
				d.norm(r, d.dx.b, layer.gFFN, layer.bFFN, d.xn2.b, chunk),
				recordBarrier(r),
				layer.moeRouter.record(r, d.xn2.b, d.moeGate.b, chunk),
				recordBarrier(r),
				r.Blit(d.dx.b, 0, residual, at*width, chunk*width),
				r.Blit(d.xn2.b, 0, normed, at*width, chunk*width),
				r.Blit(d.moeGate.b, 0, routes, at*d.nExperts, chunk*d.nExperts),
				recordBarrier(r),
			); err != nil {
				return err
			}
		}
		if i == last {
			break
		}
		if err := firstErr(
			experts.MoEAdd(normed, routes, residual, layer.moeSelectionBias, layer.moeBank, rows, d.topK, d.moeRaw, d.moeSigmoid, d.routedScale),
			recordBarrier(r),
		); err != nil {
			return err
		}
	}
	return r.Finish()
}
