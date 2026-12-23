package main

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"testing"
	"testing/synctest"
)

type testQueueEncoder struct{ released bool }

func (e *testQueueEncoder) ForwardBatch([][]int) ([][]float32, error) {
	panic("expected last-row pooling")
}
func (e *testQueueEncoder) Release() { e.released = true }

// Hold one pass while three independent clients arrive. The cancelled one
// leaves before the next submission. The two remaining suffixes share it.
func TestEmbeddingQueueCombinesWaitingClients(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		encoder := &testQueueEncoder{}
		engine := &embeddingEngine{encoder: encoder, width: 1, pooling: lastPool, normalize: -1, batchTokens: 3, batchSlots: 2, slot: make(chan struct{}, 1), jobs: make(chan embeddingJob), stop: make(chan struct{})}
		started, release := make(chan struct{}), make(chan struct{})
		var passes [][][]int
		engine.lastOnly = func(group [][]int) ([][]float32, error) {
			passes = append(passes, slices.Clone(group))
			if len(passes) == 1 {
				close(started)
				<-release
			}
			out := make([][]float32, len(group))
			for i, input := range group {
				out[i] = []float32{float32(input[0])}
			}
			return out, nil
		}
		go engine.serveEmbeddingJobs()
		submit := func(ctx context.Context, input []int) <-chan error {
			done := make(chan error, 1)
			go func() {
				out, err := engine.Embed(ctx, [][]int{input})
				if err == nil && !reflect.DeepEqual(out, [][]float32{{float32(input[0])}}) {
					err = errors.New("output delivered to wrong client")
				}
				done <- err
			}()
			return done
		}
		first := submit(t.Context(), []int{1})
		<-started
		a := submit(t.Context(), []int{2, 9})
		synctest.Wait()
		ctx, cancel := context.WithCancel(t.Context())
		abandoned := submit(ctx, []int{8})
		synctest.Wait()
		b := submit(t.Context(), []int{3})
		synctest.Wait()
		cancel()
		if err := <-abandoned; !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled request returned %v", err)
		}
		close(release)
		for _, done := range []<-chan error{first, a, b} {
			if err := <-done; err != nil {
				t.Fatal(err)
			}
		}
		if !reflect.DeepEqual(passes, [][][]int{{{1}}, {{2, 9}, {3}}}) {
			t.Fatalf("encoder submissions %v", passes)
		}
		engine.close()
		if !encoder.released {
			t.Fatal("encoder still live after close")
		}
		if err := <-submit(t.Context(), []int{4}); err == nil {
			t.Fatal("closed encoder accepted a request")
		}
	})
}

func TestEmbeddingJobsIsolateInvalidInput(t *testing.T) {
	bad := errors.New("invalid embedding token")
	e := embeddingEngine{slot: make(chan struct{}, 1)}
	e.lastOnly = func(group [][]int) ([][]float32, error) {
		out := make([][]float32, len(group))
		for i, tokens := range group {
			if tokens[0] < 0 {
				return nil, bad
			}
			out[i] = []float32{float32(tokens[0])}
		}
		return out, nil
	}
	jobs := []embeddingJob{{ctx: t.Context(), inputs: [][]int{{-1}}, done: make(chan embeddingReply, 1)}, {ctx: t.Context(), inputs: [][]int{{7}}, done: make(chan embeddingReply, 1)}}
	e.runEmbeddingJobs(jobs)
	if got := <-jobs[0].done; !errors.Is(got.err, bad) {
		t.Fatal(got)
	}
	if got := <-jobs[1].done; got.err != nil || !reflect.DeepEqual(got.hidden, [][]float32{{7}}) {
		t.Fatal(got)
	}
}
