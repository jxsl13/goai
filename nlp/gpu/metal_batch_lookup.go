package gpu

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
)

func (*batchedMetalDecoder) supportsLookup() bool { return true }

func (b *batchedMetalDecoder) verifyLookup(seq gpudecode.BatchSequence, window []int) (verified []int, err error) {
	if b.paged != nil {
		tokens, err := b.verifyLookupBatch([]gpudecode.BatchSequence{seq}, [][]int{window})
		if err != nil {
			return nil, err
		}
		return tokens[0], nil
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.dropNextDecode()
	var active [1]gpudecode.BatchSequence
	active[0] = seq
	if err := b.selectSequences(active[:], 1); err != nil {
		return nil, err
	}
	d, s := b.model, b.active[0]
	rows, pos := len(window), s.length
	if rows < 2 || rows > batchedLookupRows || rows > d.maxLen-pos {
		return nil, fmt.Errorf("nlp/gpu: invalid Metal speculative window length %d", rows)
	}
	for _, token := range window {
		if uint(token) >= uint(d.v) {
			return nil, fmt.Errorf("nlp/gpu: Metal speculative token %d outside vocabulary", token)
		}
	}
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, rows, d.v)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			b.invalidateRecurrent(1)
		}
	}()

	if d.qwen35 != nil {
		if err := b.prefillQwen35Chunk(window, s.slot, pos, rows, logits, nil, true); err != nil {
			return nil, err
		}
	} else {
		var states [2 * batchedLookupRows]uint32
		base := uint32(s.slot * d.maxLen * d.kvDim)
		for i := range window {
			states[2*i], states[2*i+1] = base, uint32(pos+i)
		}
		if err := b.forward(window, states[:2*rows], greedyLogits{logits}, nil, nil, nil); err != nil {
			return nil, err
		}
	}

	var indices [batchedLookupRows]int32
	if err := batchArgmax(logits, d.v, indices[:rows]); err != nil {
		return nil, err
	}
	verified = acceptLookupRows(b.lookupAccepted[:0], window, indices[:rows])
	b.lookupAccepted = verified
	b.foldRows([]metalTokenSpan{{slot: s.slot, pos: pos, rows: len(verified)}})
	s.length += len(verified)
	return verified, nil
}

// A grouped verification step keeps the token rows of each slot contiguous.
type metalTokenSpan struct {
	replay      *qwen35Replay // optional state before the sampling row of a single prompt
	start, rows int
	slot, pos   int
	verify      bool // keep the recurrent state until foldRows
}

func (s metalTokenSpan) fields() [4]uint32 {
	return [4]uint32{uint32(s.start), uint32(s.rows), uint32(s.slot), uint32(s.pos)}
}

type metalLookupBatch struct {
	tokens       [batchedLookupRows]int
	states       [2 * batchedLookupRows]uint32
	spans        [batchedLookupRows]metalTokenSpan
	rows, groups int
}

func (v *metalLookupBatch) append(s *metalBatchSequence, window []int, base uint32) {
	start := v.rows
	v.rows += len(window)
	copy(v.tokens[start:v.rows], window)
	for i := range window {
		row := start + i
		v.states[2*row], v.states[2*row+1] = base, uint32(s.length+i)
	}
	v.spans[v.groups] = metalTokenSpan{start: start, rows: len(window), slot: s.slot, pos: s.length, verify: true}
	v.groups++
}

func (b *batchedMetalDecoder) verifyLookupBatch(active []gpudecode.BatchSequence, windows [][]int) (_ [][]int, err error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.verifyWindows(active, windows, nil, nil)
}

// lookupPicker selects the token after the accepted drafts of one window.
// Without one, or for a window that it declines, the highest logit counts.
type lookupPicker interface {
	picksWindow(window int) bool
	pickToken(window int, accepted []int, logits gpudecode.BatchLogits) (int, error)
}

func (b *batchedMetalDecoder) verifySampledBatch(active []gpudecode.BatchSequence, windows [][]int, pick lookupPicker) ([][]int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.verifyWindows(active, windows, nil, pick)
}

// verifyWindows evaluates every window and keeps the drafts that equal the
// selected token of the row before. The last token of a result is new.
func (b *batchedMetalDecoder) verifyWindows(active []gpudecode.BatchSequence, windows [][]int, capture buffer, pick lookupPicker) (_ [][]int, err error) {
	b.dropNextDecode()
	if err := b.selectSequences(active, len(windows)); err != nil {
		return nil, err
	}
	d := b.model
	var batch metalLookupBatch
	for i, window := range windows {
		if len(window) == 0 || len(window) > d.maxLen-b.active[i].length ||
			len(window) > batchedLookupRows-batch.rows {
			return nil, fmt.Errorf("nlp/gpu: invalid grouped Metal speculative window at row %d", i)
		}
		for _, token := range window {
			if uint(token) >= uint(d.v) {
				return nil, fmt.Errorf("nlp/gpu: Metal speculative token %d outside vocabulary", token)
			}
		}
		batch.append(b.active[i], window, b.cacheBase(b.active[i]))
	}
	if b.paged != nil {
		for i, seq := range b.active[:len(active)] {
			b.paged.ends[i] = seq.length + len(windows[i])
		}
		if err := b.reservePaged(len(active)); err != nil {
			return nil, err
		}
	}
	logits, err := logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, batch.rows, d.v)
	if err != nil {
		return nil, err
	}
	defer func() {
		if err != nil {
			b.invalidateRecurrent(len(active))
		}
	}()
	scores := buffer(greedyLogits{logits})
	if pick != nil {
		scores = logits // a sampler needs exact values below the maximum too
	}
	if err := b.forwardLookupBatch(&batch, scores, capture); err != nil {
		return nil, err
	}
	var indices [batchedLookupRows]int32
	if err := batchArgmax(logits, d.v, indices[:batch.rows]); err != nil {
		return nil, err
	}
	b.lookupAccepted = slices.Grow(b.lookupAccepted[:0], batch.rows)
	var verified [batchedLookupRows][]int
	for i, window := range windows {
		span := batch.spans[i]
		start := len(b.lookupAccepted)
		if pick != nil && pick.picksWindow(i) {
			for row := range window {
				one := &metalBatchLogits{buf: &metalLogitsRow{buffer: logits, owner: b, row: span.start + row, cols: d.v}, rows: 1, cols: d.v}
				token, err := pick.pickToken(i, b.lookupAccepted[start:], one)
				if err != nil {
					return nil, err
				}
				b.lookupAccepted = append(b.lookupAccepted, token)
				if row+1 < len(window) && token != window[row+1] {
					break
				}
			}
		} else {
			b.lookupAccepted = acceptLookupRows(b.lookupAccepted, window, indices[span.start:span.start+span.rows])
		}
		verified[i] = b.lookupAccepted[start:]
		batch.spans[i].rows = len(verified[i])
	}
	b.foldRows(batch.spans[:batch.groups])
	for i, seq := range b.active[:len(active)] {
		seq.length += len(verified[i])
		if b.paged != nil {
			b.paged.trim(seq.slot, metalKVPages(seq.length))
		}
	}
	return verified[:len(active)], nil
}

func (b *batchedMetalDecoder) forwardLookupBatch(batch *metalLookupBatch, logits, capture buffer) error {
	if b.paged == nil && batch.groups == 1 && b.model.qwen35 != nil {
		span := batch.spans[0]
		if greedy, ok := logits.(greedyLogits); ok {
			logits = greedy.buffer
		}
		return b.prefillQwen35Chunk(batch.tokens[:batch.rows], span.slot, span.pos, batch.rows, logits, capture, true)
	}
	return b.forward(batch.tokens[:batch.rows], batch.states[:2*batch.rows], logits, nil, batch.spans[:batch.groups], capture)
}
