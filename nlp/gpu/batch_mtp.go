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
	verifyMTP([]gpudecode.BatchSequence, []int32, []bool) ([][]int, []bool, error)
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
	var enabled [batchedLookupRows]bool
	todo := 0
	for i, r := range b.ready {
		if r.mtp && r.end-len(r.history) > 1 && cap(r.stream.tokens)-len(r.stream.tokens) > 1 && r.ctx.Err() == nil {
			enabled[i] = true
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
	if rows < len(b.mtpGates) && !b.ungatedMTP {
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
	started := time.Now()
	verified, proposed, err := dec.verifyMTP(b.seqs[:rows], b.tokens[:rows], enabled[:rows])
	if err != nil {
		return true, err
	}
	now := time.Now()
	tokens := 0
	for _, accepted := range verified {
		tokens += len(accepted)
	}
	lost := gate != nil && slices.Contains(proposed, true) && gate.observeDraft(rows, tokens, now.Sub(started), b.metrics.Generated)
	for i, r := range b.ready {
		count := 0
		if proposed[i] {
			count = 1
		}
		b.emitVerified(r, verified[i], count, now, now, false)
	}
	if lost {
		b.metrics.MTPPauses++
		pauseMTP(leastAccepted(b.ready))
	}
	return true, nil
}

// leastAccepted returns the drafting request with the smallest share of
// accepted drafts, or nothing when all of them have finished.
func leastAccepted(ready []*scheduledBatchRequest) []*scheduledBatchRequest {
	worst, lowest := -1, 0.0
	for i, r := range ready {
		stats := r.stream.SpeculationStats()
		if !r.mtp || r.seq == nil || stats.Proposed == 0 {
			continue
		}
		if share := float64(stats.Accepted) / float64(stats.Proposed); worst < 0 || share < lowest {
			worst, lowest = i, share
		}
	}
	if worst < 0 {
		return nil
	}
	return ready[worst : worst+1]
}
