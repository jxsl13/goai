package gpu

import (
	"slices"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type mtpBatchDecoder interface {
	enableMTP() error
	mtpSlots() int
	newSequenceForMTP([]int) gpudecode.BatchSequence
	verifyMTP([]gpudecode.BatchSequence, []int32, []int) ([][]int, []int, error)
	decodeBesideMTP([]gpudecode.BatchSequence, []int32) ([]int32, time.Duration, error)
}

// pauseMTP continues the requests with ordinary decoding. Their draft caches
// cannot catch up, so only a later request can draft again.
func pauseMTP(running []*scheduledBatchRequest) SpeculativeMode {
	for _, r := range running {
		if !r.mtp {
			continue
		}
		r.mtp = false
		if seq, ok := r.seq.(interface{ suspendMTP() }); ok {
			seq.suspendMTP()
		}
	}
	return SpeculativeOff
}

func (b *batchIteration) mtpStep(dec mtpBatchDecoder) (bool, error) {
	rows := len(b.ready)
	budget := min(b.tokenBudget, batchedLookupRows) - rows
	if budget <= 0 {
		return false, nil
	}
	var depths, limits [batchedLookupRows]int
	todo := 0
	for i, r := range b.ready {
		if r.mtp && r.end-len(r.history) > 1 && cap(r.stream.tokens)-len(r.stream.tokens) > 1 && r.ctx.Err() == nil {
			depths[i] = 1
			limits[i] = min(r.end-len(r.history), cap(r.stream.tokens)-len(r.stream.tokens)) - 1
			todo++
			if todo == budget {
				break
			}
		}
	}
	if todo == 0 {
		return false, nil
	}
	var gate *mtpGate
	if rows < len(b.mtpGates) {
		gate = &b.mtpGates[rows]
		if gate.paused {
			pauseMTP(b.ready)
			return false, nil
		}
		kv := 0
		for _, r := range b.ready {
			kv += r.pos
		}
		kv /= rows
		if gate.needsPlain(kv) {
			next, elapsed, err := dec.decodeBesideMTP(b.seqs[:rows], b.tokens[:rows])
			if err != nil {
				return true, err
			}
			gate.observePlain(kv, elapsed)
			return true, b.emit(next, nil, true)
		}
	}
	if gate != nil {
		room := min(budget, mtpRows(rows)-rows) - todo
		gate.depths.deepen(b.ready, depths[:rows], limits[:rows], room)
	}
	started := time.Now()
	verified, proposed, err := dec.verifyMTP(b.seqs[:rows], b.tokens[:rows], depths[:rows])
	if err != nil {
		return true, err
	}
	now := time.Now()
	tokens := 0
	for _, accepted := range verified {
		tokens += len(accepted)
	}
	deepest := slices.Max(proposed)
	lost := gate != nil && deepest > 0 && gate.observeDraft(rows, tokens, now.Sub(started), b.metrics.Generated)
	if gate != nil && deepest > 0 {
		gate.depths.observe(deepest, now.Sub(started))
	}
	for i, r := range b.ready {
		r.mtpAccepted.observe(proposed[i], len(verified[i])-1)
		b.emitVerified(r, verified[i], proposed[i], now, now, false)
	}
	if lost {
		b.metrics.MTPPauses++
		pauseMTP(leastAccepted(b.ready))
	}
	return true, nil
}

// leastAccepted returns the drafting request whose first drafts were accepted
// least often of late, or nothing when all of them have finished.
func leastAccepted(ready []*scheduledBatchRequest) []*scheduledBatchRequest {
	worst, lowest := -1, 0.0
	for i, r := range ready {
		first := r.mtpAccepted[0]
		if !r.mtp || r.seq == nil || first.tries == 0 {
			continue
		}
		if share := first.hits / first.tries; worst < 0 || share < lowest {
			worst, lowest = i, share
		}
	}
	if worst < 0 {
		return nil
	}
	return ready[worst : worst+1]
}
