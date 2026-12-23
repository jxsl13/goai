package gpu

import "github.com/jxsl13/goai/backend/gpudecode"

// aheadLookupPause is how many plain steps in a row a stream with prompt
// lookup takes before it runs ahead. A submitted step delays a draft by one
// token, which matters where drafts follow each other closely.
const aheadLookupPause = 4

func runsAhead(dec gpudecode.BatchedLlama) bool {
	d, ok := dec.(aheadBatchDecoder)
	return ok && d.canDecodeAhead()
}

func (s *BatchScheduler) hasWaiting() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.waiting) != 0
}

// pendingAhead reports whether a live request has a submitted step.
func (b *batchIteration) pendingAhead() bool {
	if b.ahead != nil && b.ahead.seq == nil {
		b.ahead = nil
	}
	return b.ahead != nil
}

// decodeGreedy decodes one token for each ready row. A lone stream has its
// following step submitted as well if that step is certain to be needed. Only
// a stop token or a cancellation can still end the stream before it.
func (b *batchIteration) decodeGreedy(dec gpudecode.BatchedLlama, rows int) ([]int32, error) {
	d, ok := dec.(aheadBatchDecoder)
	if !ok || rows != 1 || !b.pendingAhead() && !(runsAhead(dec) && b.startsAhead(b.ready[0])) {
		return dec.Decode(b.seqs[:rows], b.tokens[:rows])
	}
	r := b.ready[0]
	next, ahead, err := d.decodeAhead(b.seqs[0], b.tokens[0], b.startsAhead(r))
	b.ahead = nil
	if err != nil {
		return nil, err
	}
	if ahead {
		b.ahead = r
	}
	return []int32{next}, nil
}

func (b *batchIteration) startsAhead(r *scheduledBatchRequest) bool {
	tokens := len(r.history) + 1 // with the token of this step
	return b.alone && r.pos+1 == len(r.history) && tokens < r.end && r.greedy() && !r.mtp && !r.drafts &&
		r.ctx.Err() == nil && cap(r.stream.tokens)-len(r.stream.tokens) > 1 &&
		(r.lookup == nil || b.plainSteps >= aheadLookupPause)
}
