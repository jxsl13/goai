package gpu

import (
	"context"
	"io"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
)

// slowPrefillDecoder counts prompt rows per pass and takes 1 ms for each, or
// 4 ms after the first throttled passes.
type slowPrefillDecoder struct {
	schedulerTestDecoder
	throttled int
	passes    []int
	known     []int
}

func (d *slowPrefillDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	next := make([]int32, len(active))
	for i, seq := range active {
		seq.(*rememberingSequence).pos += len(prompts[i])
		d.passes = append(d.passes, len(prompts[i]))
		row := time.Millisecond
		if d.throttled > 0 && len(d.passes) > d.throttled {
			row *= 4
		}
		time.Sleep(time.Duration(len(prompts[i])) * row)
	}
	return next, nil
}

func (d *slowPrefillDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	for _, seq := range active {
		seq.(*rememberingSequence).pos++
	}
	return slices.Clone(tokens), nil
}

func (d *slowPrefillDecoder) Ctx() int { return 4096 }
func (d *slowPrefillDecoder) NewSequence() gpudecode.BatchSequence {
	return d.NewSequenceForPrompt(nil)
}
func (d *slowPrefillDecoder) NewSequenceForPrompt(prompt []int) gpudecode.BatchSequence {
	if d.active == d.slots {
		return nil
	}
	d.active++
	n := 0
	for n < min(len(d.known), len(prompt)-1) && d.known[n] == prompt[n] {
		n++
	}
	return &rememberingSequence{schedulerTestSequence{owner: &d.schedulerTestDecoder, pos: n}, d}
}

type rememberingSequence struct {
	schedulerTestSequence
	dec *slowPrefillDecoder
}

func (s *rememberingSequence) RememberPrompt([]int)          {}
func (s *rememberingSequence) RememberConsumed(tokens []int) { s.dec.known = slices.Clone(tokens) }

func drain(t *testing.T, stream *BatchStream) {
	t.Helper()
	for {
		if _, err := stream.Next(context.Background()); err == io.EOF {
			return
		} else if err != nil {
			t.Fatal(err)
		}
	}
}

func TestBackgroundPrefill(t *testing.T) {
	prompt := make([]int, 1000)
	for i := range prompt {
		prompt[i] = i + 1
	}
	start := func(t *testing.T) (*slowPrefillDecoder, *BatchScheduler) {
		dec := &slowPrefillDecoder{schedulerTestDecoder: schedulerTestDecoder{slots: 1}}
		s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(s.Close)
		return dec, s
	}
	submit := func(t *testing.T, s *BatchScheduler) *BatchStream {
		stream, err := s.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: 1})
		if err != nil {
			t.Fatal(err)
		}
		return stream
	}
	t.Run("idle", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec, s := start(t)
			if err := s.Prefill(BatchRequest{Prompt: prompt}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(5 * time.Second)
			synctest.Wait()
			if len(dec.known) != len(prompt)-1 || dec.active != 0 {
				t.Fatalf("kept %d of %d tokens, %d slots busy", len(dec.known), len(prompt)-1, dec.active)
			}
			if m := s.Metrics(); m.Generated != 0 || m.Running != 0 {
				t.Fatalf("a background prompt counted as a request: %+v", m)
			}
			stream := submit(t, s)
			drain(t, stream)
			synctest.Wait()
			if got := stream.CachedPromptTokens(); got != len(prompt)-1 {
				t.Fatalf("the request reused %d tokens", got)
			}
		})
	})
	t.Run("interrupted", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec, s := start(t)
			if err := s.Prefill(BatchRequest{Prompt: prompt}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(300 * time.Millisecond)
			synctest.Wait()
			passes := len(dec.passes)
			stream := submit(t, s)
			drain(t, stream)
			synctest.Wait()
			got := stream.CachedPromptTokens()
			if done := sum(dec.passes[:passes]); got != done {
				t.Fatalf("the request waited for more than the running step: reused %d tokens, %d were done", got, done)
			}
			if total := sum(dec.passes); total != len(prompt)-1 {
				t.Fatalf("evaluated %d prompt rows for %d", total, len(prompt)-1)
			}
			if longest := slices.Max(dec.passes[:passes]); longest > 128 {
				t.Fatalf("a background step of %d rows takes %d ms", longest, longest)
			}
		})
	})
	t.Run("behind requests", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec, s := start(t)
			stream := submit(t, s)
			other := slices.Clone(prompt)
			other[0] = 7
			if err := s.Prefill(BatchRequest{Prompt: other}); err != nil {
				t.Fatal(err)
			}
			drain(t, stream)
			synctest.Wait()
			if stream.CachedPromptTokens() != 0 || dec.passes[0] < 512 {
				t.Fatalf("the request did not run first: passes %v", dec.passes)
			}
		})
	})
	t.Run("slower device", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec, s := start(t)
			dec.throttled = 3
			if err := s.Prefill(BatchRequest{Prompt: prompt}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(10 * time.Second)
			synctest.Wait()
			if want := []int{32, 64, 64, 64, 32, 32}; !slices.Equal(dec.passes[:len(want)], want) {
				t.Fatalf("steps of %v rows, want %v first", dec.passes, want)
			}
		})
	})
	t.Run("media", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec, s := start(t)
			if err := s.Prefill(BatchRequest{Prompt: prompt, Media: make([]PromptMedia, 1)}); err != nil {
				t.Fatal(err)
			}
			synctest.Wait()
			if len(dec.passes) != 0 {
				t.Fatalf("evaluated a prompt with media: %v", dec.passes)
			}
		})
	})
	t.Run("without reuse", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			dec, s := start(t)
			if err := s.Prefill(BatchRequest{Prompt: prompt, CachePrompt: new(false)}); err != nil {
				t.Fatal(err)
			}
			time.Sleep(time.Second)
			synctest.Wait()
			if len(dec.passes) != 0 {
				t.Fatalf("evaluated a prompt that cannot be kept: %v", dec.passes)
			}
		})
	})
}

func sum(v []int) (n int) {
	for _, x := range v {
		n += x
	}
	return n
}
