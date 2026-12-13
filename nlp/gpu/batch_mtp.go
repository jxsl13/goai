package gpu

import (
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type mtpBatchDecoder interface {
	enableMTP() error
	mtpSlots() int
	newSequenceForMTP([]int) gpudecode.BatchSequence
	verifyMTP([]gpudecode.BatchSequence, []int32, []bool) ([][]int, []bool, error)
}

func pauseMTPUnderLoad(running []*scheduledBatchRequest) SpeculativeMode {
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
	verified, proposed, err := dec.verifyMTP(b.seqs[:rows], b.tokens[:rows], enabled[:rows])
	if err != nil {
		return true, err
	}
	now := time.Now()
	for i, r := range b.ready {
		count := 0
		if proposed[i] {
			count = 1
		}
		b.emitVerified(r, verified[i], count, now, now, false)
	}
	return true, nil
}
