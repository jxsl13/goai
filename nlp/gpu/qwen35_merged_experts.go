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

func (b *batchedMetalDecoder) canMergeExpertTail(fullRows, chunk, tail int) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.model.mergeMLX4Tail(fullRows, chunk, tail)
}

// Both the calibrated 256-row chunk and the default 512-row chunk
// can share expert reads with a grouped tail. On M2 Pro the savings
// disappeared as the combined pass approached 1536 rows.
func (d *Decoder) mergeMLX4Tail(fullRows, chunk, tail int) bool {
	const maxRows = 1280
	return (chunk == metalBatchTile || chunk == metalBatchTile/2) &&
		fullRows >= chunk && tail < chunk && fullRows <= maxRows-tail && d.groupsMLX4Prompt(tail)
}

func (d *Decoder) groupsMLX4Prompt(rows int) bool {
	if rows < groupedExpertRows || d.qwen35 == nil || !d.qwen35.mlx4Experts || d.expertStream != nil || len(d.blocks) == 0 {
		return false
	}
	bank, ok := d.blocks[0].moeBank.(interface{ GroupsMLX4Prompt(int) bool })
	return ok && bank.GroupsMLX4Prompt(rows)
}

// prefillMergedExperts appends chunks of one prompt in a single
// pass without scoring them. An expert's weights are read once for the rows of
// all chunks. Everything else runs chunk by chunk with the buffers and shapes
// of an ordinary pass, because the width of a product decides its rounding,
// and rounding can change which experts a token selects. An optional
// prefix ends inside the second chunk, whose scan saves the checkpoint.
func (b *batchedMetalDecoder) prefillMergedExperts(sequence gpudecode.BatchSequence, prompt []int32, chunk int, prefix []int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if err := b.selectSequences([]gpudecode.BatchSequence{sequence}, 1); err != nil {
		return err
	}
	d, seq := b.model, b.active[0]
	if chunk < 1 || len(prompt) < chunk || len(prompt) > d.maxLen-seq.length {
		return fmt.Errorf("nlp/gpu: invalid merged prefill of %d rows in chunks of %d", len(prompt), chunk)
	}
	if tail := len(prompt) % chunk; tail != 0 && !d.mergeMLX4Tail(len(prompt)-tail, chunk, tail) {
		return fmt.Errorf("nlp/gpu: unsupported merged prefill tail of %d rows", tail)
	}
	if prefix != nil && (seq.length != 0 || len(prompt) > 2*chunk || len(prefix) <= chunk ||
		len(prefix) >= len(prompt) || len(prefix)%metalKVPageTokens != 0) {
		return fmt.Errorf("nlp/gpu: invalid merged checkpoint boundary")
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
	var snapshot growBuffer
	var replay *qwen35Replay
	if prefix != nil && b.prefixes != nil && !seq.slotOnlyCache() && seq.maxSnapshots >= 0 {
		snapshot = seq.promptState()
		if snapshot.b != nil {
			replay = &qwen35Replay{data: snapshot.b, rows: len(prefix) - chunk}
		}
	}
	// An idle slot can retain the first chunk for a different header
	// that branches before the checkpoint in the second chunk.
	parked := -1
	if replay != nil {
		parked = b.checkpointSlot(metalBatchTile)
		if parked >= 0 {
			b.dropSlotPrefix(parked)
			b.paged.trim(parked, 0)
		}
	}
	if err := b.forwardMergedExperts(tokens, states, seq, chunk, replay, parked); err != nil {
		if replay != nil {
			b.releasePrefixState(snapshot)
		}
		b.invalidateRecurrent(1)
		return err
	}
	if parked >= 0 {
		if entry := b.paged.publishPrefix(seq, prefix[:chunk]); entry != nil {
			b.prefixEpoch++
			b.prefixes[parked] = metalSlotPrefix{
				used: b.prefixEpoch, lora: seq.loraKey(),
				parked: metalPrefixDigest{length: chunk, key: entry.key},
			}
		}
	}
	if replay != nil {
		b.publishReplay(seq, prefix, snapshot, sharedCheckpoint)
	}
	seq.length += len(prompt)
	return nil
}

func (b *batchedMetalDecoder) forwardMergedExperts(tokens []int, states []uint32, seq *metalBatchSequence, chunk int, replay *qwen35Replay, parked int) error {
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
	// Match the standalone tail's dense projections, including the
	// preceding layer's shared expert. Full chunks retain their own mode.
	group := d.qwen35.mlx4PromptRecorder(r, rows%chunk)
	if group != nil {
		defer group.SetGroupedExpertPrefill(false)
	}
	last := len(d.blocks) - 1
	for i, layer := range d.blocks {
		for at := 0; at < rows; at += chunk {
			count := min(chunk, rows-at)
			if group != nil {
				group.SetGroupedExpertPrefill(count < chunk)
			}
			part := metalTokenSpan{rows: count, slot: seq.slot, pos: seq.length + at}
			if at == chunk {
				part.replay = replay
			}
			if err := r.Blit(residual, at*width, d.dx.b, 0, count*width); err != nil {
				return err
			}
			if i > 0 {
				// The shared expert adds to the residual after the routed ones.
				if err := firstErr(
					r.Blit(normed, at*width, d.xn2.b, 0, count*width),
					recordBarrier(r),
					d.recordSharedExpert(r, d.blocks[i-1], d.xn2.b, count),
				); err != nil {
					return err
				}
			}
			if err := recordBarrier(r); err != nil {
				return err
			}
			rowStates := states[2*at : 2*(at+count)]
			if layer.dnet == nil && i == last {
				if err := firstErr(b.recordPagedQwen35KV(r, appendKV, i, count, rowStates), recordBarrier(r)); err != nil {
					return err
				}
				continue
			}
			if layer.dnet != nil {
				batch, err := b.qwen35SpanBatch([]metalTokenSpan{part})
				if err != nil {
					return err
				}
				if err := d.recordQwen35DeltaRows(r, native, s, layer, count, batch); err != nil {
					return err
				}
				if at == 0 && parked >= 0 {
					if err := firstErr(recordBarrier(r), d.qwen35.copyDeltaSlot(r, layer.dnet, seq.slot, parked)); err != nil {
						return err
					}
				}
			} else if err := b.recordPagedQwen35Attention(r, s, layer, i, count, rowStates, true); err != nil {
				return err
			}
			if err := recordBarrier(r); err != nil {
				return err
			}
			if i == last {
				continue
			}
			if err := firstErr(
				d.norm(r, d.dx.b, layer.gFFN, layer.bFFN, d.xn2.b, count),
				recordBarrier(r),
				layer.moeRouter.record(r, d.xn2.b, d.moeGate.b, count),
				recordBarrier(r),
				r.Blit(d.dx.b, 0, residual, at*width, count*width),
				r.Blit(d.xn2.b, 0, normed, at*width, count*width),
				r.Blit(d.moeGate.b, 0, routes, at*d.nExperts, count*d.nExperts),
				recordBarrier(r),
			); err != nil {
				return err
			}
		}
		if group != nil {
			group.SetGroupedExpertPrefill(false)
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
