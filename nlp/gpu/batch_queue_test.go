package gpu

import (
	"context"
	"errors"
	"fmt"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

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

type pausedGrowthDecoder struct {
	schedulerTestDecoder
	err   atomic.Pointer[error]
	tries atomic.Int32
}

func (d *pausedGrowthDecoder) reserveBatchKV([]gpudecode.BatchSequence, [][]int32) error {
	d.tries.Add(1)
	if err := d.err.Load(); err != nil {
		return *err
	}
	return nil
}

// A macOS memory warning pauses pool growth. The only running request has to
// wait for its end, because no other request can give up pages.
func TestBatchWaitsForKVGrowth(t *testing.T) {
	run := func(name string, refusal error, check func(*testing.T, *BatchScheduler, *pausedGrowthDecoder, *BatchStream, context.CancelFunc)) {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				dec := &pausedGrowthDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 2}}
				dec.err.Store(&refusal)
				s, err := newBatchScheduler(dec, BatchSchedulerConfig{MaxWaiting: 2})
				if err != nil {
					t.Fatal(err)
				}
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				stream, err := s.Submit(ctx, BatchRequest{Prompt: []int{10}, MaxNew: 2})
				if err != nil {
					t.Fatal(err)
				}
				go s.run()
				defer s.Close()
				check(t, s, dec, stream, cancel)
			})
		})
	}
	run("clears", errMetalKVGrowthPaused, func(t *testing.T, s *BatchScheduler, dec *pausedGrowthDecoder, first *BatchStream, _ context.CancelFunc) {
		time.Sleep(kvGrowthLimit - time.Second)
		second, err := s.Submit(t.Context(), BatchRequest{Prompt: []int{20}, MaxNew: 2})
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Second / 2)
		if m := s.Metrics(); m.Running != 1 || m.Waiting != 1 {
			t.Errorf("during the pause: %d running, %d waiting, want 1 and 1", m.Running, m.Waiting)
		}
		if tries, most := dec.tries.Load(), int32(kvGrowthLimit/kvGrowthPoll); tries > most {
			t.Errorf("%d attempts during the pause, want at most %d", tries, most)
		}
		dec.err.Store(nil)
		expectTokens(t, t.Context(), first, 11, 2)
		expectTokens(t, t.Context(), second, 21, 2)

		// A later pause gets the full time again.
		dec.err.Store(new(errMetalKVGrowthPaused))
		third, err := s.Submit(t.Context(), BatchRequest{Prompt: []int{30}, MaxNew: 2})
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(kvGrowthLimit - time.Second)
		dec.err.Store(nil)
		expectTokens(t, t.Context(), third, 31, 2)
	})
	run("lasts", errMetalKVGrowthPaused, func(t *testing.T, s *BatchScheduler, dec *pausedGrowthDecoder, stream *BatchStream, _ context.CancelFunc) {
		start := time.Now()
		if _, err := stream.Next(t.Context()); !errors.Is(err, errMetalKVGrowthPaused) {
			t.Errorf("lasting pause: %v", err)
		}
		if waited := time.Since(start); waited < kvGrowthLimit || waited > kvGrowthLimit+time.Second {
			t.Errorf("gave up after %v, want %v", waited, kvGrowthLimit)
		}
		// The next request starts its own wait.
		next, err := s.Submit(t.Context(), BatchRequest{Prompt: []int{20}, MaxNew: 2})
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(kvGrowthLimit / 2)
		dec.err.Store(nil)
		expectTokens(t, t.Context(), next, 21, 2)
	})
	run("canceled", errMetalKVGrowthPaused, func(t *testing.T, _ *BatchScheduler, _ *pausedGrowthDecoder, stream *BatchStream, cancel context.CancelFunc) {
		time.Sleep(time.Second + kvGrowthPoll/2) // between two attempts
		cancel()
		start := time.Now()
		if _, err := stream.Next(t.Context()); !errors.Is(err, context.Canceled) || time.Since(start) != 0 {
			t.Errorf("canceled during the pause: %v after %v", err, time.Since(start))
		}
	})
	run("closed", errMetalKVGrowthPaused, func(t *testing.T, s *BatchScheduler, _ *pausedGrowthDecoder, stream *BatchStream, _ context.CancelFunc) {
		time.Sleep(time.Second + kvGrowthPoll/2) // between two attempts
		start := time.Now()
		s.Close()
		if _, err := stream.Next(t.Context()); !errors.Is(err, ErrBatchSchedulerClosed) || time.Since(start) != 0 {
			t.Errorf("closed during the pause: %v after %v", err, time.Since(start))
		}
	})
	run("pool full", errMetalKVPoolExhausted, func(t *testing.T, _ *BatchScheduler, _ *pausedGrowthDecoder, stream *BatchStream, _ context.CancelFunc) {
		start := time.Now()
		if _, err := stream.Next(t.Context()); !errors.Is(err, errMetalKVPoolExhausted) || time.Since(start) != 0 {
			t.Errorf("full pool: %v after %v", err, time.Since(start))
		}
	})
	t.Run("background", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec := &pausedGrowthDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 2}}
			dec.err.Store(new(errMetalKVGrowthPaused))
			s, err := newBatchScheduler(dec, BatchSchedulerConfig{})
			if err != nil {
				t.Fatal(err)
			}
			go s.run()
			defer s.Close()
			if err := s.Prefill(BatchRequest{Prompt: []int{10, 11, 12}, CachePrompt: new(true)}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(time.Second)
			if tries := dec.tries.Load(); tries != 1 {
				t.Errorf("background prompt tried %d times, want 1", tries)
			}
		})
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
