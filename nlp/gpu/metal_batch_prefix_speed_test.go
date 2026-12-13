//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestMetalConcurrentPromptPrefixSpeed compares cold bursts with and without
// prefix coalescing. Loading and admission run before the timed interval.
func TestMetalConcurrentPromptPrefixSpeed(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_CONCURRENT_PREFIX")
	if path == "" {
		t.Skip("set GOAI_TEST_QWEN35_CONCURRENT_PREFIX to a Qwen3.5 GGUF")
	}
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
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
	const slots, shared, contextSize = 4, 1024, 2048
	prefix := codec.Encode(strings.Repeat("Use the supplied context to answer accurately, directly and briefly. ", 256))[:shared]
	prompts := make([][]int, slots)
	expected := 0
	for i := range prompts {
		prompts[i] = append(slices.Clone(prefix), codec.Encode(fmt.Sprintf("\nRequest %d: explain one practical example.", i))...)
		expected += len(prompts[i]) - 1
	}

	run := func(reuse bool) (time.Duration, []int) {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, contextSize)
		if err != nil {
			t.Fatal(err)
		}
		gate := make(chan struct{})
		var release sync.Once
		probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder), admit: gate}
		scheduler, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: reuse})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		defer scheduler.Close()
		defer release.Do(func() { close(gate) })
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		streams := make([]*BatchStream, slots)
		for i, prompt := range prompts {
			streams[i], err = scheduler.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1})
			if err != nil {
				t.Fatal(err)
			}
		}

		start := time.Now()
		release.Do(func() { close(gate) })
		ids := make([]int, slots)
		for i, stream := range streams {
			ids[i], err = stream.Next(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := stream.Next(ctx); err != io.EOF {
				t.Fatalf("stream finished with %v", err)
			}
		}
		elapsed := time.Since(start)
		scheduler.Close()
		metrics := scheduler.Metrics()
		saved := 0
		if reuse {
			saved = (slots - 1) * shared
		}
		if metrics.PrefillTokens != uint64(expected-saved) || metrics.PrefillTokensReused != uint64(saved) {
			t.Fatalf("reuse=%t prefilled %d and reused %d, want %d and %d",
				reuse, metrics.PrefillTokens, metrics.PrefillTokensReused, expected-saved, saved)
		}
		return elapsed, ids
	}

	_, reference := run(false)
	run(true)
	var times [2]time.Duration
	for _, reuse := range []bool{false, true, true, false} {
		elapsed, ids := run(reuse)
		if !slices.Equal(reference, ids) {
			t.Fatalf("reuse=%t changed first tokens: %v / %v", reuse, ids, reference)
		}
		index := 0
		if reuse {
			index = 1
		}
		times[index] += elapsed
		t.Logf("reuse=%t all first tokens %s", reuse, elapsed)
	}
	t.Logf("reused / cold %.4f", float64(times[1])/float64(times[0]))
}

func TestMetalQwenSharedSystemCheckpointSpeed(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_CONCURRENT_PREFIX")
	if path == "" {
		t.Skip("set GOAI_TEST_QWEN35_CONCURRENT_PREFIX to a Qwen3.5 GGUF")
	}
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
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
	const shared, contextSize = 1024, 2048
	prefix := codec.Encode(strings.Repeat("Use the supplied context to answer accurately and directly. ", 256))[:shared]
	first := append(slices.Clone(prefix), codec.Encode("\nDescribe a geometric illustration.")...)
	second := append(slices.Clone(prefix), codec.Encode("\nSummarize an experimental result.")...)
	run := func(reuse bool) (time.Duration, int) {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, contextSize)
		if err != nil {
			t.Fatal(err)
		}
		probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
		scheduler, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: reuse})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		defer scheduler.Close()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		query := func(prompt []int) (int, int) {
			t.Helper()
			stream, err := scheduler.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1})
			if err != nil {
				t.Fatal(err)
			}
			token, err := stream.Next(ctx)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := stream.Next(ctx); err != io.EOF {
				t.Fatalf("stream finished with %v", err)
			}
			return token, stream.CachedPromptTokens()
		}

		query(first)
		before := probe.prefilled
		start := time.Now()
		token, cached := query(second)
		elapsed := time.Since(start)
		expected := 0
		if reuse {
			expected = shared
		}
		if cached != expected || probe.prefilled-before != len(second)-1-expected {
			t.Fatalf("reuse=%t cached %d and prefilled %d, want %d and %d",
				reuse, cached, probe.prefilled-before, expected, len(second)-1-expected)
		}
		return elapsed, token
	}

	_, reference := run(false)
	run(true)
	var times [2]time.Duration
	for _, reuse := range []bool{false, true, true, false} {
		elapsed, token := run(reuse)
		if token != reference {
			t.Fatalf("reuse=%t changed first token: %d / %d", reuse, token, reference)
		}
		index := 0
		if reuse {
			index = 1
		}
		times[index] += elapsed
		t.Logf("reuse=%t second request first token %s", reuse, elapsed)
	}
	t.Logf("reused / cold %.4f", float64(times[1])/float64(times[0]))
}
