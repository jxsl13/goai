package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
)

// metalAheadPages is the KV space a lone stream takes from the free list at
// once. The page table must not change while a submitted step can read it, so
// a stream can only run ahead within the pages that it already holds.
const metalAheadPages = 8

// metalDecodeAhead is a greedy step that was submitted before the host knew
// its input. The step before it selects the token on the GPU, and this one
// starts by decoding that token's embedding row. The GPU does not wait for
// the host between the two.
type metalDecodeAhead struct {
	table gpudecode.Weight // embedding rows, or nil if the GPU cannot decode them
	ids   buffer           // selected tokens of the last two steps, as raw bits
	slot  int              // element of ids that the step writes
	r     recorder         // nil without a submitted step
	seq   *metalBatchSequence
	token int32 // its input, known once the step before it is complete
}

type tokenPathRecorder interface {
	GreedyToken(logits, tokens buffer, slot, width int) error
	CanGatherToken(table gpudecode.Weight, width int) bool
	GatherToken(table gpudecode.Weight, tokens buffer, slot int, out buffer, scale float32) error
}

// aheadBatchDecoder can start the next greedy step of a lone stream before
// the caller has seen the token that it continues from.
type aheadBatchDecoder interface {
	canDecodeAhead() bool
	// decodeAhead returns what Decode would. With more it also submits the
	// following step and reports whether it did. The next call must then be
	// for the same sequence and the returned token, unless the sequence ends.
	decodeAhead(seq gpudecode.BatchSequence, token int32, more bool) (next int32, ahead bool, err error)
}

// setupDecodeAhead enables running ahead for models whose output projection
// doubles as the embedding table. A separate table stays out of GPU memory.
func (b *batchedMetalDecoder) setupDecodeAhead(raw *gguf.RawFileHandle) {
	d := b.model
	if _, separate := raw.Tensors["output.weight"]; separate || !d.ops.asyncEncode || d.mlaCompact {
		return
	}
	if d.waitsForHost() || d.qwen35 != nil && d.qwen35.qwen4 != nil {
		return // these steps need the token or the routing on the host
	}
	out, ok := d.out.(quantLinear)
	if !ok {
		return
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return
	}
	defer r.Free()
	if path, ok := r.(tokenPathRecorder); ok && path.CanGatherToken(out.w, d.d) {
		b.ahead.table = out.w
	}
}

func (b *batchedMetalDecoder) canDecodeAhead() bool { return b.ahead.table != nil }

func (b *batchedMetalDecoder) decodeAhead(handle gpudecode.BatchSequence, token int32, more bool) (int32, bool, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	a := &b.ahead
	if a.r != nil && (a.seq != handle || a.token != token) {
		b.dropAhead()
	}
	if a.r == nil {
		b.dropNextDecode()
	}
	if err := b.prepare([]gpudecode.BatchSequence{handle}, []int32{token}); err != nil {
		return 0, false, err
	}
	// The rotary angles behind an image go through one buffer per decoder.
	next, err := b.runAhead(more && len(b.active[0].media) == 0)
	if err != nil {
		b.waitAhead()
		b.invalidateRecurrent(1)
		return 0, false, err
	}
	b.advance(1)
	if a.r == nil && b.paged != nil {
		seq := b.active[0]
		b.paged.trim(seq.slot, metalKVPages(seq.length))
	}
	a.token = next
	return next, a.r != nil, nil
}

func (b *batchedMetalDecoder) runAhead(more bool) (int32, error) {
	d, a, seq := b.model, &b.ahead, b.active[0]
	if a.ids == nil {
		ids, err := d.ops.newBuffer(make([]float32, 2))
		if err != nil {
			return 0, err
		}
		a.ids = ids
	}
	scratch, err := d.scratchForRows(1)
	if err != nil {
		return 0, err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	r, slot := a.r, a.slot
	a.r = nil
	if r == nil {
		if more && b.paged != nil {
			b.takeAheadPages(seq)
		}
		if err := b.uploadInputs(b.tokens[:1], b.states[:2]); err != nil {
			return 0, err
		}
		if b.lora != nil {
			if err := b.uploadLoRA(b.states[:2]); err != nil {
				return 0, err
			}
		}
		if r, err = b.submitAhead(b.states[:2], -1, slot); err != nil {
			return 0, err
		}
	}
	defer r.Free()
	end := seq.length + 2 // positions in use after the following step
	if more && end <= d.maxLen && (b.paged == nil || metalKVPages(end) <= len(b.paged.pages[seq.slot])) {
		states := [2]uint32{b.states[0], b.states[1] + 1}
		// Without an early submission the next call starts the step.
		if ahead, err := b.submitAhead(states[:], slot, slot^1); err == nil {
			a.r, a.seq, a.slot = ahead, seq, slot^1
		}
	}
	if err := r.Wait(); err != nil {
		return 0, err
	}
	var ids [2]float32
	if err := a.ids.DownloadF32(ids[:]); err != nil {
		return 0, err
	}
	next := math.Float32bits(ids[slot])
	if int(next) >= d.v {
		return 0, fmt.Errorf("nlp/gpu: Metal selected token %d outside vocabulary", next)
	}
	return int32(next), nil
}

// submitAhead starts one step. Its input is the token in element from of the
// selected tokens, or the uploaded embedding if from is negative.
func (b *batchedMetalDecoder) submitAhead(states []uint32, from, to int) (recorder, error) {
	d, a := b.model, &b.ahead
	acquire := d.ops.newDecodeRecorder
	if acquire == nil {
		acquire = d.ops.newRecorder
	}
	r, err := acquire()
	if err != nil {
		return nil, err
	}
	path, ok := r.(tokenPathRecorder)
	if !ok {
		err = fmt.Errorf("nlp/gpu: Metal recorder cannot select tokens")
	} else if from >= 0 {
		err = firstErr(path.GatherToken(a.table, a.ids, from, d.dx.b, d.embMult), recordBarrier(r))
	}
	if err == nil {
		err = b.recordHidden(r, 1, states, true, nil, nil, nil)
	}
	if err == nil {
		err = firstErr(d.recordLogits(r, greedyLogits{d.logits.b}, 1), recordBarrier(r))
	}
	if err == nil {
		err = path.GreedyToken(d.logits.b, a.ids, to, d.v)
	}
	if err == nil {
		err = r.Commit()
	}
	if err != nil {
		r.Free()
		return nil, err
	}
	return r, nil
}

// takeAheadPages extends a stream from the free list. It evicts no cached
// prompt and does not grow the pool.
func (b *batchedMetalDecoder) takeAheadPages(seq *metalBatchSequence) {
	p := b.paged
	want := metalKVPages(min(seq.length+metalAheadPages*metalKVPageTokens, b.model.maxLen))
	for len(p.pages[seq.slot]) < want && len(p.free) > 0 {
		p.appendPage(seq.slot, b.takePagedPage())
	}
}

// waitAhead completes a submitted step without using its result.
func (b *batchedMetalDecoder) waitAhead() error {
	r := b.ahead.r
	if r == nil {
		return nil
	}
	b.ahead.r = nil
	defer r.Free()
	return r.Wait()
}

// dropAhead completes a submitted step whose result is not wanted. The KV
// row past the end is harmless, but a recurrent state cannot go back.
func (b *batchedMetalDecoder) dropAhead() {
	if b.ahead.r == nil {
		return
	}
	_ = b.waitAhead() // the step's outputs are discarded either way
	if seq := b.ahead.seq; b.model.qwen35 != nil && b.slots[seq.slot] == seq {
		b.dropSequence(seq)
	}
}

// keepAhead completes the submitted step of a sequence that has ended and
// counts its input, the last token of the answer, as consumed. A follow-up
// prompt that repeats the answer then continues from there.
func (b *batchedMetalDecoder) keepAhead(seq *metalBatchSequence, tokens []int) ([]int, bool) {
	if b.ahead.r == nil || b.ahead.seq != seq {
		return tokens, true
	}
	if b.waitAhead() != nil {
		if b.model.qwen35 != nil {
			b.dropSequence(seq)
		}
		return tokens, b.model.qwen35 == nil
	}
	seq.length++
	return append(tokens[:len(tokens):len(tokens)], int(b.ahead.token)), true
}
