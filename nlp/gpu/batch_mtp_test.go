package gpu

import (
	"context"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type mtpAdmissionDecoder struct {
	schedulerTestDecoder
	draftAdmissions int
}

func (d *mtpAdmissionDecoder) enableMTP() error { return nil }

func (d *mtpAdmissionDecoder) mtpSlots() int { return d.slots }

func (d *mtpAdmissionDecoder) newSequenceForMTP([]int) gpudecode.BatchSequence {
	seq := d.NewSequence()
	if seq != nil {
		d.draftAdmissions++
	}
	return seq
}

func (d *mtpAdmissionDecoder) verifyMTP([]gpudecode.BatchSequence, []int32, []bool) ([][]int, []bool, error) {
	panic("admission test does not decode")
}

func TestMTPAdmissionDistinguishesQueueFromActiveCapacity(t *testing.T) {
	for _, tc := range []struct {
		slots, wantDraftAdmissions int
	}{{4, 4}, {16, 0}} {
		dec := &mtpAdmissionDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: tc.slots}}
		s := &BatchScheduler{
			dec: dec, mtpSlots: tc.slots,
			cfg: BatchSchedulerConfig{TokenBudget: 32, Speculative: SpeculativeMTP},
		}
		for range 16 {
			s.waiting = append(s.waiting, &scheduledBatchRequest{
				ctx: context.Background(), mtp: true, stream: new(BatchStream),
			})
		}
		if active := s.admit(new(batchIteration), nil); len(active) != tc.slots || dec.draftAdmissions != tc.wantDraftAdmissions {
			t.Fatalf("%d slots with 16 queued: %d active and %d drafted, want %d active and %d drafted",
				tc.slots, len(active), dec.draftAdmissions, tc.slots, tc.wantDraftAdmissions)
		}
	}
}
