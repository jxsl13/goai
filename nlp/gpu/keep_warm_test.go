package gpu

import (
	"context"
	"errors"
	"io"
	"testing"
	"testing/synctest"
	"time"
)

type warmTestDecoder struct {
	schedulerTestDecoder
	touched int
	err     error
}

func (d *warmTestDecoder) touchWeights() error { d.touched++; return d.err }

func warmReply(t *testing.T, s *BatchScheduler) {
	t.Helper()
	stream, err := s.Submit(t.Context(), BatchRequest{Prompt: []int{4}, MaxNew: 2})
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := stream.Next(context.Background()); err == io.EOF {
			return
		} else if err != nil {
			t.Fatal(err)
		}
	}
}

func TestBatchSchedulerKeepsIdleModelWarm(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dec := &warmTestDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 1}}
		s, err := NewBatchScheduler(dec, BatchSchedulerConfig{KeepWarm: func(idle time.Duration) bool { return idle < 10*time.Second }})
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		for request := range 2 {
			before := dec.touched
			warmReply(t, s)
			time.Sleep(time.Minute)
			synctest.Wait()
			if got := dec.touched - before; got < 18 || got > 20 {
				t.Fatalf("request %d: %d reads in a minute with a limit of 10 s, want one every 500 ms", request, got)
			}
		}
	})
}

func TestBatchSchedulerStopsWarmingAfterError(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		dec := &warmTestDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 1}, err: errors.New("lost device")}
		s, err := NewBatchScheduler(dec, BatchSchedulerConfig{KeepWarm: func(time.Duration) bool { return true }})
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		time.Sleep(time.Minute)
		synctest.Wait()
		if dec.touched != 1 {
			t.Fatalf("%d reads after a failure, want 1", dec.touched)
		}
		warmReply(t, s) // requests still run
	})
}
