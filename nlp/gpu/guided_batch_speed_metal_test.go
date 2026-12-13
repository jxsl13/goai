//go:build darwin && cgo

package gpu

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestMetalGuidedDecodeSpeed compares the same generated token stream at full
// occupancy. The accepting regex keeps the vocabulary eligible, so the
// measured difference comes from guide transitions and device masking.
func TestMetalGuidedDecodeSpeed(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_GUIDED_SPEED")
	if path == "" || !metal.Available() {
		t.Skip("set GOAI_TEST_QWEN35_GUIDED_SPEED to a local Qwen3.5-9B GGUF and run on Metal")
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	codec, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	const slots, steps = 64, 24
	dec, err := NewBatchedMetalFromGGUF(raw, slots, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	prefiller := dec.(gpudecode.BatchedLlamaPrefiller)
	vocab := make([]string, len(raw.Metadata["tokenizer.ggml.tokens"].([]any)))
	for id := range vocab {
		vocab[id] = codec.Decode([]int{id})
	}
	guide, err := nlp.NewRegexGuide(`(?s:.)*`, vocab)
	if err != nil {
		t.Fatal(err)
	}
	prompt := codec.Encode("Explain the difference between sorting a slice in place and sorting a copy.")
	prompts := make([][]int32, slots)
	for i := range prompts {
		prompts[i] = make([]int32, len(prompt))
		for j, id := range prompt {
			prompts[i][j] = int32(id)
		}
	}

	run := func(guided bool, length int) (time.Duration, []int) {
		t.Helper()
		active := make([]gpudecode.BatchSequence, slots)
		step := batchIteration{ready: make([]*scheduledBatchRequest, slots)}
		for i := range active {
			active[i] = dec.NewSequence()
			if active[i] == nil {
				t.Fatalf("slot %d unavailable", i)
			}
			defer active[i].Release()
		}
		next, err := prefiller.Prefill(active, prompts)
		if err != nil {
			t.Fatal(err)
		}
		for i, seq := range active {
			request := &scheduledBatchRequest{
				ctx: context.Background(), seq: seq, pos: len(prompt), logprobs: -1,
				history: append(slices.Clone(prompt), int(next[i])),
				end:     len(prompt) + 2 + length,
				stream:  &BatchStream{tokens: make(chan BatchToken, length)},
			}
			if guided {
				request.sampler = guide.Sampler(nlp.Greedy(), -1)
			}
			step.ready[i] = request
		}

		start := time.Now()
		for range length {
			if guided {
				logits, err := dec.Logits(active, next)
				if err != nil {
					t.Fatal(err)
				}
				if err := step.emit(nil, logits, false); err != nil {
					t.Fatal(err)
				}
			} else {
				next, err = dec.Decode(active, next)
				if err != nil {
					t.Fatal(err)
				}
				if err := step.emit(next, nil, true); err != nil {
					t.Fatal(err)
				}
			}
			for i, request := range step.ready {
				next[i] = int32(request.history[len(request.history)-1])
			}
		}
		elapsed := time.Since(start)
		ids := make([]int, 0, slots*length)
		for _, request := range step.ready {
			ids = append(ids, request.history[len(prompt)+1:]...)
		}
		return elapsed, ids
	}

	run(false, 2)
	run(true, 2)
	var elapsed [2]time.Duration
	var reference []int
	for _, guided := range []bool{false, true, true, false} {
		duration, ids := run(guided, steps)
		if reference == nil {
			reference = ids
		} else if !slices.Equal(reference, ids) {
			t.Fatalf("guided=%t changed generated token IDs", guided)
		}
		index := 0
		if guided {
			index = 1
		}
		elapsed[index] += duration
		t.Logf("guided=%t %.3f ms/token", guided, float64(duration.Microseconds())/float64(1000*slots*steps))
	}
	ratio := float64(elapsed[1]) / float64(elapsed[0])
	t.Logf("guided / unguided %.4f", ratio)
	if ratio > 1.10 {
		t.Fatalf("guided decode took %.1f%% of unguided time, want at most 110%%", 100*ratio)
	}
}
