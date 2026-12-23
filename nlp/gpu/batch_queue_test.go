package gpu

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"testing/synctest"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type queuePressureDecoder struct {
	schedulerTestDecoder
	pressure func()
}

func (d *queuePressureDecoder) reserveBatchKV(seqs []gpudecode.BatchSequence, _ [][]int32) error {
	if len(seqs) > 1 && d.pressure != nil {
		d.pressure()
		d.pressure = nil
		return errMetalKVPoolExhausted
	}
	return nil
}

func TestBatchQueueUnderKVPressure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dec := &queuePressureDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 2}}
		s, err := newBatchScheduler(dec, BatchSchedulerConfig{MaxWaiting: 2})
		if err != nil {
			t.Fatal(err)
		}
		submit := func(ctx context.Context, token int) (*BatchStream, error) {
			return s.Submit(ctx, BatchRequest{Prompt: []int{token}, MaxNew: 2})
		}
		first, err := submit(t.Context(), 10)
		if err != nil {
			t.Fatal(err)
		}
		yielded, err := submit(t.Context(), 20)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		var queued, canceled *BatchStream
		dec.pressure = func() {
			var err error
			queued, err = submit(t.Context(), 30)
			if err != nil {
				t.Error(err)
			}
			canceled, err = submit(ctx, 40)
			if err != nil {
				t.Error(err)
			}
		}
		go s.run()
		defer s.Close()
		synctest.Wait()
		if got := s.Metrics().Waiting; got != 3 {
			t.Fatalf("waiting after KV yield = %d, want 3", got)
		}
		if _, err := submit(t.Context(), 50); !errors.Is(err, ErrBatchQueueFull) {
			t.Errorf("overfull queue accepted submission: %v", err)
		}
		// Admission stays paused until the first client drains its stream.
		cancel()
		synctest.Wait()
		if got := s.Metrics().Waiting; got != 2 {
			t.Fatalf("waiting after cancellation = %d, want 2", got)
		}
		if _, err := canceled.Next(t.Context()); !errors.Is(err, context.Canceled) {
			t.Fatalf("canceled waiter: %v", err)
		}
		expectTokens(t, t.Context(), first, 11, 2)
		expectTokens(t, t.Context(), queued, 31, 2)
		expectTokens(t, t.Context(), yielded, 21, 2)
	})
}

func BenchmarkBatchAdmissionBlocked(b *testing.B) {
	for _, waiting := range []int{0, 16, 64, 1024} {
		b.Run(fmt.Sprintf("waiting=%d", waiting), func(b *testing.B) {
			s, err := newBatchScheduler(&schedulerTestDecoder{slots: 16}, BatchSchedulerConfig{
				MaxWaiting: waiting, Admit: func(state AdmissionState) bool { return state.Running < 16 },
			})
			if err != nil {
				b.Fatal(err)
			}
			submit := func() {
				ctx, cancel := context.WithCancel(b.Context())
				b.Cleanup(cancel)
				if _, err := s.Submit(ctx, BatchRequest{Prompt: []int{1}, MaxNew: 16}); err != nil {
					b.Fatal(err)
				}
			}
			for range 16 {
				submit()
			}
			step := new(batchIteration)
			running := s.admit(step, nil)
			for range waiting {
				submit()
			}
			b.ReportAllocs()
			for b.Loop() {
				running = s.admit(step, running)
			}
			if len(running) != 16 || s.Metrics().Waiting != waiting {
				b.Fatal("unexpected admission")
			}
			for _, r := range running {
				r.finish(nil)
			}
			for _, r := range s.waiting {
				r.finish(nil)
			}
		})
	}
}
