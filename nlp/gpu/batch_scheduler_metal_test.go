//go:build darwin && cgo

package gpu

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func TestMetalMixedStep(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	t.Run("contiguous", func(t *testing.T) { checkMetalMixedStep(t) })
	if (metal.Backend{}).PagedF16KVAvailable() {
		t.Run("paged", func(t *testing.T) { checkMetalMixedStep(t, WithMetalKVPoolTokens(128)) })
		t.Run("pagedQ8", func(t *testing.T) { checkMetalMixedStep(t, WithMetalKVPoolTokens(128), WithMetalKVQ8()) })
		t.Run("pagedQ8Q4", func(t *testing.T) { checkMetalMixedStep(t, WithMetalKVPoolTokens(128), WithMetalKVQ8Q4()) })
	}
}

func checkMetalMixedStep(t *testing.T, options ...MetalBatchOption) {
	t.Helper()
	d, err := NewBatchedMetalFromGGUF(mappedLlamaFixture(t), 4, 32, options...)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	m := d.(*batchedMetalDecoder)
	decode, appendPrompt, serial, serialPrompt := d.NewSequence(), d.NewSequence(), d.NewSequence(), d.NewSequence()
	defer decode.Release()
	defer appendPrompt.Release()
	defer serial.Release()
	defer serialPrompt.Release()
	inputs := [][]int32{{4}, {12, 8, 29}}
	_, mixed, err := m.mixedStep([]gpudecode.BatchSequence{decode, appendPrompt}, inputs, 1, false)
	if err != nil {
		t.Fatal(err)
	}
	defer mixed.Free()
	reference, err := d.Logits([]gpudecode.BatchSequence{serial}, inputs[0])
	if err != nil {
		t.Fatal(err)
	}
	defer reference.Free()
	checkMixedLogits(t, mixed, reference)
	if _, err := m.Prefill([]gpudecode.BatchSequence{serialPrompt}, inputs[1:]); err != nil {
		t.Fatal(err)
	}
	if decode.Len() != 1 || appendPrompt.Len() != len(inputs[1]) {
		t.Fatal("mixed step advanced incorrect sequence lengths")
	}
	next, err := d.Logits([]gpudecode.BatchSequence{appendPrompt}, []int32{21})
	if err != nil {
		t.Fatal(err)
	}
	defer next.Free()
	want, err := d.Logits([]gpudecode.BatchSequence{serialPrompt}, []int32{21})
	if err != nil {
		t.Fatal(err)
	}
	defer want.Free()
	checkMixedLogits(t, next, want)
}

func TestMetalBatchCachePrefillMatchesPredictingPrefill(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35", "qwen35-checkpoint"} {
		t.Run(arch, func(t *testing.T) {
			const contextSize = 128
			var raw *gguf.RawFileHandle
			if arch == "qwen35-checkpoint" {
				path := os.Getenv("GOAI_TEST_PAGED_QWEN_GGUF")
				if path == "" {
					t.Skip("set GOAI_TEST_PAGED_QWEN_GGUF to Qwen3.5 Q4_K_M")
				}
				var err error
				raw, err = gguf.OpenRaw(path)
				if err != nil {
					t.Fatal(err)
				}
				defer raw.Close()
			} else {
				raw = batchPrefixFixture(t, arch, contextSize)
			}
			decoder, err := NewBatchedQuantMetalFromGGUF(raw, 4, contextSize, WithMetalKVPoolBytes(32<<20))
			if err != nil {
				t.Fatal(err)
			}
			defer decoder.Close()
			prefiller := decoder.(*batchedMetalDecoder)
			cached := []gpudecode.BatchSequence{decoder.NewSequence(), decoder.NewSequence()}
			reference := []gpudecode.BatchSequence{decoder.NewSequence(), decoder.NewSequence()}
			for _, seq := range append(slices.Clone(cached), reference...) {
				if seq == nil {
					t.Fatal("could not reserve a Metal batch sequence")
				}
				defer seq.Release()
			}
			prefixes := [][]int32{make([]int32, 29), make([]int32, 31)}
			for row, prefix := range prefixes {
				for i := range prefix {
					prefix[i] = int32(7 + (row*17+i)%29)
				}
			}
			for _, prompts := range [][][]int32{prefixes, {{4}, {12}}, {{21, 22, 23}, {42, 43}}} {
				if err := cacheBatchPrompts(prefiller, cached, prompts); err != nil {
					t.Fatal(err)
				}
				if _, err := prefiller.Prefill(reference, prompts); err != nil {
					t.Fatal(err)
				}
				for i := range cached {
					if got, want := cached[i].Len(), reference[i].Len(); got != want {
						t.Fatalf("slot %d has length %d, want %d", i, got, want)
					}
				}
			}
			tokens := []int32{27, 21}
			got, err := decoder.Logits(cached, tokens)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Free()
			want, err := decoder.Logits(reference, tokens)
			if err != nil {
				t.Fatal(err)
			}
			defer want.Free()
			if arch == "llama" {
				checkMixedLogits(t, got, want)
				return
			}
			actual, expected := make([]float32, got.Rows()*got.Cols()), make([]float32, want.Rows()*want.Cols())
			if err := got.DownloadF32(actual); err != nil {
				t.Fatal(err)
			}
			if err := want.DownloadF32(expected); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(actual, expected) {
				t.Fatal("Qwen cache-only prefill changed the next logits")
			}
		})
	}
}

func checkMixedLogits(t *testing.T, got, want gpudecode.BatchLogits) {
	t.Helper()
	if got.Rows() != want.Rows() || got.Cols() != want.Cols() {
		t.Fatal("mixed logits have the wrong shape")
	}
	a, b := make([]float32, got.Rows()*got.Cols()), make([]float32, want.Rows()*want.Cols())
	if err := got.DownloadF32(a); err != nil {
		t.Fatal(err)
	}
	if err := want.DownloadF32(b); err != nil {
		t.Fatal(err)
	}
	for i, v := range a {
		delta := math.Abs(float64(v - b[i]))
		if math.IsNaN(delta) || delta > .01 {
			t.Fatalf("logit %d differs by %g", i, delta)
		}
	}
}

type scheduledSample struct {
	tokens    []int
	submitted time.Time
	emitted   []time.Time
	finished  time.Time
	err       error
}

func schedulerPrompts(t testing.TB, raw *gguf.RawFileHandle) []BatchRequest {
	t.Helper()
	tokenizer, err := nlp.SPMFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	const contextText = "A research team is studying how local libraries share resources. It tracks circulation, travel time, and reader demand across several towns. Each branch has a different collection, so a transfer can help one reader while reducing availability in another town. The study compares transfer policies and records their effect on participation and operating costs. "
	const user = "<|user|>\n"
	const assistant = "</s>\n<|assistant|>\n"
	requests := []BatchRequest{
		{Prompt: tokenizer.Encode(user + "Describe how a small library can organize a summer reading program." + assistant), MaxNew: 120},
		{MaxNew: 8},
		{MaxNew: 8},
		{Prompt: tokenizer.Encode(user + "What are three benefits of reading fiction?" + assistant), MaxNew: 8},
		{Prompt: tokenizer.Encode(user + "Explain the difference between borrowing a book and buying it." + assistant), MaxNew: 8},
		{Prompt: tokenizer.Encode(user + "Name the capital of France." + assistant), MaxNew: 8},
		{Prompt: tokenizer.Encode(user + "Give a simple example of a renewable energy source and explain how it works." + assistant), MaxNew: 8},
		{Prompt: tokenizer.Encode(user + "How many minutes are in two hours?" + assistant), MaxNew: 8},
	}
	contextTokens := tokenizer.Encode(user + strings.Repeat(contextText, 80))
	for i, question := range []string{"What is the main purpose of this study?", "Name two measurements that the team records."} {
		suffix := tokenizer.Encode("\n" + question + assistant)
		requests[i+1].Prompt = append(slices.Clone(contextTokens[:2000-len(suffix)]), suffix...)
	}
	for i, r := range requests {
		requests[i].Prompt = append([]int{1}, r.Prompt...)
	}
	return requests
}

func schedulerFixture(t testing.TB) *gguf.RawFileHandle {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	path := os.Getenv("GOAI_TINYLLAMA_GGUF")
	if path == "" {
		t.Skip("set GOAI_TINYLLAMA_GGUF to TinyLlama Q4_K_M")
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	return raw
}

func scheduledLoad(t testing.TB, s *BatchScheduler, requests []BatchRequest) ([]scheduledSample, time.Duration) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	var wg sync.WaitGroup
	defer wg.Wait()
	results := make([]scheduledSample, len(requests))
	progress := make(chan struct{}, requests[0].MaxNew)
	start := time.Now()

	for i, r := range requests {
		if i != 0 {
			wait := 1
			if i == 1 {
				wait = 9
			}
			for range wait {
				select {
				case <-progress:
				case <-ctx.Done():
					cancel()
					t.Fatal(ctx.Err())
				}
			}
		}
		results[i].submitted = time.Now()
		stream, err := s.Submit(ctx, r)
		if err != nil {
			cancel()
			t.Fatal(err)
		}
		wg.Go(func() {
			result := &results[i]
			for {
				token, err := stream.Next(ctx)
				if err != nil {
					result.err, result.finished = err, time.Now()
					return
				}
				result.tokens = append(result.tokens, token)
				result.emitted = append(result.emitted, time.Now())
				if i == 0 {
					progress <- struct{}{}
				}
			}
		})
	}
	wg.Wait()
	for i, r := range results {
		if r.err != io.EOF || len(r.tokens) != requests[i].MaxNew {
			t.Fatalf("request %d emitted %d tokens, terminal error %v", i, len(r.tokens), r.err)
		}
	}
	return results, time.Since(start)
}

func TestMetalBatchSchedulerStaggered(t *testing.T) {
	raw := schedulerFixture(t)
	requests := schedulerPrompts(t, raw)
	want, err := NewBatchedMetalFromGGUF(raw, 4, 2048)
	if err != nil {
		t.Fatal(err)
	}
	defer want.Close()
	reference := make([][]int, len(requests))
	for i, r := range requests {
		out, err := GenerateBatch(want, []BatchRequest{r})
		if err != nil {
			t.Fatal(err)
		}
		reference[i] = out[0][len(r.Prompt):]
	}
	dec, err := NewBatchedMetalFromGGUF(raw, 4, 2048)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	results, _ := scheduledLoad(t, s, requests)
	for i, r := range results {
		if !slices.Equal(r.tokens, reference[i]) {
			t.Errorf("request %d generated %v, want %v", i, r.tokens, reference[i])
		}
	}
	if !results[3].emitted[0].Before(results[0].finished) {
		t.Fatal("late request waited until first stream finished")
	}
	var steady, mixed []time.Duration
	for i, at := range results[0].emitted[1:] {
		delta := at.Sub(results[0].emitted[i])
		if i < 7 {
			steady = append(steady, delta)
		} else if !at.After(maxTime(results[1].emitted[0], results[2].emitted[0])) {
			mixed = append(mixed, delta)
		}
	}
	slices.Sort(steady)
	if len(mixed) == 0 {
		t.Fatal("no decode intervals overlapped either long prefill")
	}
	ratio := float64(slices.Max(mixed)) / float64(steady[len(steady)/2])
	t.Logf("steady median ITL %v, maximum during long prefill %v (%.2fx)", steady[len(steady)/2], slices.Max(mixed), ratio)
	if ratio >= 16 {
		t.Fatalf("maximum mixed ITL %.2fx steady median exceeds budget", ratio)
	}
}

func maxTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

func BenchmarkMetalBatchSchedulerStaggered(b *testing.B) {
	raw := schedulerFixture(b)
	requests := schedulerPrompts(b, raw)
	dec, err := NewBatchedMetalFromGGUF(raw, 4, 2048)
	if err != nil {
		b.Fatal(err)
	}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{})
	if err != nil {
		dec.Close()
		b.Fatal(err)
	}
	defer s.Close()
	var ttft, itl []time.Duration
	var tokens int
	var elapsed time.Duration
	for b.Loop() {
		results, total := scheduledLoad(b, s, requests)
		elapsed += total
		for _, r := range results {
			tokens += len(r.tokens)
			ttft = append(ttft, r.emitted[0].Sub(r.submitted))
			for i, at := range r.emitted[1:] {
				itl = append(itl, at.Sub(r.emitted[i]))
			}
		}
	}
	slices.Sort(ttft)
	slices.Sort(itl)
	p := func(data []time.Duration, q int) float64 {
		return float64(data[(len(data)*q+99)/100-1]) / float64(time.Millisecond)
	}
	b.ReportMetric(float64(tokens)/elapsed.Seconds(), "tok/s")
	b.ReportMetric(p(ttft, 50), "ttft_p50_ms")
	b.ReportMetric(p(ttft, 99), "ttft_p99_ms")
	b.ReportMetric(p(itl, 99), "itl_p99_ms")
}

func TestMetalGreedyPrefillReuse(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := batchPrefixFixture(t, "llama", 128)
	prompt := []int{3, 17, 42, 9, 77}
	for _, mode := range []SpeculativeMode{SpeculativeOff, SpeculativeAuto} {
		t.Run(string(mode), func(t *testing.T) {
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 128)
			if err != nil {
				t.Fatal(err)
			}
			dec.(*batchedMetalDecoder).shortPrefillTile = len(prompt)
			var steps []int
			sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{
				ReusePrompt: true, Speculative: mode,
				ObserveDecode: func(d DecodeTiming) { steps = append(steps, d.KVTokens) },
			})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			t.Cleanup(sch.Close)
			ctx := context.Background()
			var first int
			extended := append(slices.Clone(prompt), 7, 11, 12)
			for i, tc := range []struct {
				input  []int
				cached int
			}{
				{prompt, 0}, {prompt, len(prompt)},
				{extended, len(prompt)}, {extended, len(extended)},
			} {
				stream, err := sch.Submit(ctx, BatchRequest{Prompt: tc.input, MaxNew: 1})
				if err != nil {
					t.Fatal(err)
				}
				token, err := stream.Next(ctx)
				if err != nil || stream.CachedPromptTokens() != tc.cached {
					t.Fatalf("request %d reused %d rows, want %d, err %v", i, stream.CachedPromptTokens(), tc.cached, err)
				}
				if _, err := stream.Next(ctx); err != io.EOF {
					t.Fatalf("terminal error %v", err)
				}
				if i%2 == 0 {
					first = token
				} else if token != first {
					t.Fatalf("cached token %d, prefill token %d", token, first)
				}
			}
			// Exact repeats sample the resident row. The three-token
			// extension fits even though the entire prompt exceeds the tile.
			if len(steps) != 0 {
				t.Fatalf("decode timing positions %v", steps)
			}
		})
	}
}

func TestMetalRecurrentGreedyPrefill(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 1, 128, WithMetalKVPoolTokens(128))
	if err != nil {
		t.Fatal(err)
	}
	prompt := []int{3, 17, 42, 9, 7}
	dec.(*batchedMetalDecoder).shortPrefillTile = len(prompt)
	var steps []int
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{
		ReusePrompt: true, Speculative: SpeculativeOff,
		ObserveDecode: func(d DecodeTiming) { steps = append(steps, d.KVTokens) },
	})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	ctx := context.Background()
	var first int
	// Both fresh requests sample from prefill. The second also saves
	// the recurrent state needed to replay the third request.
	for i, reuse := range []bool{false, true, true} {
		stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, CachePrompt: &reuse})
		if err != nil {
			t.Fatal(err)
		}
		token, err := stream.Next(ctx)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(ctx); err != io.EOF {
			t.Fatalf("request %d: %v", i, err)
		}
		if i == 0 {
			first = token
		}
		want := 0
		if i == 2 {
			want = len(prompt)
		}
		if token != first || stream.CachedPromptTokens() != want || len(steps) != 0 {
			t.Fatalf("request %d: token %d (first %d), cached %d (want %d), decode steps %v", i, token, first, stream.CachedPromptTokens(), want, steps)
		}
	}
}

func TestMetalDenseMixedPromptAlignment(t *testing.T) {
	raw := schedulerFixture(t)
	if metal.DeviceName() != "Apple M2 Pro" || raw.Tensors["blk.0.ffn_gate.weight"].GGType != uint32(gguf.Q4_K) {
		t.Skip("requires mapped Q4_K on M2 Pro")
	}
	for _, cached := range []bool{false, true} {
		d, err := NewBatchedMetalFromGGUF(raw, 4, 512, WithMetalKVPoolTokens(2048), WithMetalBatchWeightCache(cached))
		if err != nil {
			t.Fatal(err)
		}
		b := d.(*batchedMetalDecoder)
		rows := b.mixedPromptRows(3, 256, 512)
		d.Close()
		want := 253
		if rows != want {
			t.Fatalf("weight cache %t: got %d mixed prompt rows, want %d", cached, rows, want)
		}
	}
}

func TestDensePrefillSelectedRows(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	t.Run("contiguous", func(t *testing.T) { checkDensePrefillSelectedRows(t) })
	if (metal.Backend{}).PagedF16KVAvailable() {
		t.Run("paged", func(t *testing.T) { checkDensePrefillSelectedRows(t, WithMetalKVPoolTokens(1024)) })
		t.Run("pagedQ8", func(t *testing.T) { checkDensePrefillSelectedRows(t, WithMetalKVPoolTokens(1024), WithMetalKVQ8()) })
		t.Run("pagedQ8Q4", func(t *testing.T) { checkDensePrefillSelectedRows(t, WithMetalKVPoolTokens(1024), WithMetalKVQ8Q4()) })
	}
}

func checkDensePrefillSelectedRows(t *testing.T, opts ...MetalBatchOption) {
	t.Helper()
	raw := batchPrefixFixture(t, "llama", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 8, 128, opts...)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	var selected, full []gpudecode.BatchSequence
	for range 4 {
		a, c := dec.NewSequence(), dec.NewSequence()
		defer a.Release()
		defer c.Release()
		selected = append(selected, a)
		full = append(full, c)
	}
	// Include a first row already in place, an overlapping sequence of
	// moves, and prompts that cross KV page boundaries.
	for _, lengths := range [][4]int{{1, 2, 1, 44}, {35, 8, 33, 12}} {
		prompts := make([][]int32, len(lengths))
		for i, n := range lengths {
			prompts[i] = make([]int32, n)
			for j := range n {
				prompts[i][j] = int32(1 + (31*i+j*7)%120)
			}
		}
		b.denseTile = 0
		want, err := b.Prefill(full, prompts)
		if err != nil {
			t.Fatal(err)
		}
		b.denseTile = 64
		got, err := b.Prefill(selected, prompts)
		if err != nil || !slices.Equal(got, want) {
			t.Fatalf("prompt lengths %v: got %v, want %v, err %v", lengths, got, want, err)
		}
	}
	tokens := []int32{7, 18, 29, 40}
	got, err := dec.Logits(selected, tokens)
	if err != nil {
		t.Fatal(err)
	}
	defer got.Free()
	want, err := dec.Logits(full, tokens)
	if err != nil {
		t.Fatal(err)
	}
	defer want.Free()
	checkMixedLogits(t, got, want)
}

func TestMetalSampledPrefill(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := batchPrefixFixture(t, "llama", 128)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 128)
	if err != nil {
		t.Fatal(err)
	}
	dec.(*batchedMetalDecoder).shortPrefillTile = 8
	var steps []int
	sch, err := NewBatchScheduler(dec, BatchSchedulerConfig{
		ReusePrompt: true, Speculative: SpeculativeOff,
		ObserveDecode: func(d DecodeTiming) { steps = append(steps, d.KVTokens) },
	})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer sch.Close()
	run := func(req BatchRequest, wantCached int) BatchToken {
		t.Helper()
		req.MaxNew = 1
		stream, err := sch.Submit(t.Context(), req)
		if err != nil {
			t.Fatal(err)
		}
		token, err := stream.NextToken(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(t.Context()); err != io.EOF {
			t.Fatalf("finish: %v", err)
		}
		if got := stream.CachedPromptTokens(); got != wantCached {
			t.Fatalf("cached %d, want %d", got, wantCached)
		}
		return token
	}
	prompt := []int{3, 17, 42, 9, 77}
	first := run(BatchRequest{Prompt: prompt, Sampler: &nlp.Sampler{Temperature: 1, TopK: 1}}, 0)
	extended := append(slices.Clone(prompt), 7, 8, 11, 12)
	forced := (first.ID + 1) % 128
	req := BatchRequest{Prompt: extended, LogitBias: map[int]float32{first.ID: float32(math.Inf(-1)), forced: 100}, Logprobs: new(2)}
	got := run(req, len(prompt))
	if got.ID != forced || len(got.Logprobs) != 3 || got.Logprobs[0].ID != forced {
		t.Fatalf("biased suffix: %+v", got)
	}
	for _, s := range got.Logprobs {
		if s.ID == first.ID || math.IsNaN(float64(s.Logprob)) {
			t.Fatalf("invalid score: %+v", s)
		}
	}
	replay := run(req, len(extended))
	// Sampled decode timing is published after the stream closes.
	sch.Close()
	if replay.ID != got.ID || len(replay.Logprobs) != 3 || len(steps) != 0 {
		t.Fatalf("replay %+v, decode steps %v", replay, steps)
	}
}

func TestMetalRecurrentSampledPrefill(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(256))
	if err != nil {
		t.Fatal(err)
	}
	dec.(*batchedMetalDecoder).shortPrefillTile = 64
	// Occupy slot zero to exercise the scan's physical slot index.
	held := dec.NewSequence()
	if held == nil {
		dec.Close()
		t.Fatal("missing first slot")
	}
	var steps []int
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{
		ReusePrompt: true, Speculative: SpeculativeOff,
		ObserveDecode: func(d DecodeTiming) { steps = append(steps, d.KVTokens) },
	})
	if err != nil {
		held.Release()
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	defer held.Release()
	prompt := []int{3, 17, 42, 9, 7}
	var want []int
	for i, reuse := range []bool{false, true, true} {
		stream, err := s.Submit(t.Context(), BatchRequest{
			Prompt: prompt, MaxNew: 4, CachePrompt: &reuse, Logprobs: new(2),
			LogitBias: map[int]float32{0: float32(math.Inf(-1))},
		})
		if err != nil {
			t.Fatal(err)
		}
		var ids []int
		for {
			token, err := stream.NextToken(t.Context())
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			if token.ID == 0 || len(token.Logprobs) != 3 || token.Logprobs[0].ID != token.ID {
				t.Fatalf("invalid sampled token %+v", token)
			}
			ids = append(ids, token.ID)
		}
		if i == 0 {
			want = ids
		}
		if len(ids) != 4 || !slices.Equal(ids, want) {
			t.Fatalf("request %d tokens %v, want %v", i, ids, want)
		}
		if got := stream.CachedPromptTokens(); got != []int{0, 0, len(prompt) - 1}[i] {
			t.Fatalf("request %d reused %d", i, got)
		}
	}
	s.Close()
	// Only the exact replay needs a separate final prompt row.
	if !slices.Equal(steps, []int{5, 6, 7, 5, 6, 7, 4, 5, 6, 7}) {
		t.Fatalf("decode steps %v", steps)
	}
}

func TestMetalRecurrentPrefillReplayLogits(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(256))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	// Keep slot zero occupied. Two-row extensions retain convolution
	// history from the previous request, including across page boundaries.
	held := b.NewSequence()
	defer held.Release()
	var prompt []int
	for _, width := range []int{2, 2, 3, 27, 32, 2} {
		start := len(prompt)
		suffix := make([]int32, width)
		for j := range suffix {
			token := 1 + (17*(start+j)+9)%61
			prompt = append(prompt, token)
			suffix[j] = int32(token)
		}
		seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		if seq.Len() != start {
			t.Fatalf("extension at %d got %d cached", start, seq.Len())
		}
		prefix := prompt[:len(prompt)-1]
		_, want, err := b.prefill([]gpudecode.BatchSequence{seq}, [][]int32{suffix}, prefillScores, prefix)
		if err != nil {
			t.Fatal(err)
		}
		seq.RememberConsumed(prompt)
		seq.Release()
		replay := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		if replay.Len() != len(prefix) {
			t.Fatalf("replayed %d tokens, want %d", replay.Len(), len(prefix))
		}
		got, err := b.Logits([]gpudecode.BatchSequence{replay}, suffix[width-1:])
		if err != nil {
			t.Fatal(err)
		}
		checkMixedLogits(t, got, want)
		got.Free()
		want.Free()
		replay.RememberConsumed(prompt)
		replay.Release()
	}
}

func TestMetalSharedPrefillReplay(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(256))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	prompt := make([]int, metalKVPageTokens+1)
	tokens := make([]int32, len(prompt))
	for i := range tokens {
		prompt[i] = 1 + i%19
		tokens[i] = int32(prompt[i])
	}
	leader := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	defer leader.Release()
	leader.maxSnapshots = 1
	active := []gpudecode.BatchSequence{leader}
	const start = 17
	if err := b.prefillBatchCache(active, [][]int32{tokens[:start]}); err != nil {
		t.Fatal(err)
	}
	leader.RememberPrompt(prompt[:start])
	size := b.checkpointBytes
	if size == 0 {
		t.Fatal("missing initial private checkpoint")
	}
	_, want, err := b.prefill(active, [][]int32{tokens[start:]}, prefillScores, prompt[:metalKVPageTokens])
	if err != nil {
		t.Fatal(err)
	}
	defer want.Free()
	if b.checkpointBytes != size || b.paged.states.Len() != 1 || b.prefixes[leader.slot].state.b != nil {
		t.Fatalf("checkpoint transfer used %d bytes, want %d with one shared state", b.checkpointBytes, size)
	}
	// The leader still owns both its KV and the final sampling row.
	follower := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	defer follower.Release()
	if follower.Len() != metalKVPageTokens || b.paged.pages[follower.slot][0] != b.paged.pages[leader.slot][0] {
		t.Fatalf("follower reused %d tokens, pages %v", follower.Len(), b.paged.pages)
	}
	got, err := b.Logits([]gpudecode.BatchSequence{follower}, tokens[metalKVPageTokens:])
	if err != nil {
		t.Fatal(err)
	}
	defer got.Free()
	checkMixedLogits(t, got, want)
	if b.paged.pages[follower.slot][1] == b.paged.pages[leader.slot][1] {
		t.Fatal("shared writable sampling page")
	}
}

func TestMetalLiveExtensionPrefill(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 1, 128, WithMetalKVPoolTokens(128), WithMetalSlotOnlyCache())
	if err != nil {
		t.Fatal(err)
	}
	b := dec.(*batchedMetalDecoder)
	b.shortPrefillTile = 8
	var steps []int
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{
		ReusePrompt: true, MaxCheckpoints: -1, Speculative: SpeculativeOff,
		ObserveDecode: func(d DecodeTiming) { steps = append(steps, d.KVTokens) },
	})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	prompt := []int{3, 17, 42, 9, 7, 2, 13, 16, 19, 1, 7}
	var last int
	for i, tc := range []struct {
		end, cached int
		scores      *int
	}{
		{5, 0, nil}, {9, 5, nil}, {11, 9, new(2)}, {11, 11, new(2)},
	} {
		stream, err := s.Submit(t.Context(), BatchRequest{Prompt: prompt[:tc.end], MaxNew: 1, Logprobs: tc.scores})
		if err != nil {
			t.Fatal(err)
		}
		token, err := stream.NextToken(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(t.Context()); err != io.EOF {
			t.Fatalf("finish: %v", err)
		}
		if got := stream.CachedPromptTokens(); got != tc.cached {
			t.Fatalf("request %d reused %d, want %d", i, got, tc.cached)
		}
		if tc.scores != nil && (len(token.Logprobs) != 3 || token.Logprobs[0].ID != token.ID) {
			t.Fatalf("invalid scores %+v", token)
		}
		if i == 3 && token.ID != last {
			t.Fatalf("resident token %d, extension token %d", token.ID, last)
		}
		last = token.ID
	}
	s.Close()
	// The resident row needs no rewind even with checkpoints disabled.
	if len(steps) != 0 {
		t.Fatalf("standalone decode positions %v", steps)
	}
}

func TestMetalResidentReplaySampling(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			raw := batchPrefixFixture(t, arch, 128)
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(256))
			if err != nil {
				t.Fatal(err)
			}
			dec.(*batchedMetalDecoder).shortPrefillTile = 8
			s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, Speculative: SpeculativeOff})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			defer s.Close()
			run := func(req BatchRequest, want int) []int {
				t.Helper()
				stream, err := s.Submit(t.Context(), req)
				if err != nil {
					t.Fatal(err)
				}
				var out []int
				for {
					token, err := stream.NextToken(t.Context())
					if err == io.EOF {
						break
					}
					if err != nil {
						t.Fatal(err)
					}
					if req.Logprobs != nil && (len(token.Logprobs) != 3 || token.Logprobs[0].ID != token.ID) {
						t.Fatalf("invalid scores %+v", token)
					}
					out = append(out, token.ID)
				}
				if got := stream.CachedPromptTokens(); got != want {
					t.Fatalf("cached %d, want %d", got, want)
				}
				return out
			}
			req := BatchRequest{Prompt: []int{1, 2, 3, 4, 5}, MaxNew: 1}
			first := run(req, 0)[0]
			forced := (first + 1) % 64
			req.LogitBias = map[int]float32{first: float32(math.Inf(-1)), forced: 100}
			req.Logprobs = new(2)
			if got := run(req, 5)[0]; got != forced {
				t.Fatalf("replayed %d, want %d", got, forced)
			}
			req.LogitBias, req.Logprobs = nil, nil
			req.MaxNew = 4
			warm := run(req, 5)
			req.CachePrompt = new(false)
			cold := run(req, 0)
			if !slices.Equal(warm, cold) || warm[0] != first {
				t.Fatalf("warm %v cold %v", warm, cold)
			}
			req.CachePrompt = nil
			req.MaxNew = 1
			run(req, 0)
			run(BatchRequest{Prompt: []int{8, 9, 10, 11, 12}, MaxNew: 1}, 0)
			if got := run(req, len(req.Prompt)-1)[0]; got != first {
				t.Fatalf("intervening request changed token to %d", got)
			}
		})
	}
}

func TestMetalRecurrentHeaderReplay(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 256)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 256, WithMetalKVPoolTokens(512))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	held := b.NewSequence()
	defer held.Release()
	for _, tail := range []int{1, 2, 3, 7, 32, 60} {
		const header = 64
		prompt := make([]int, header+tail+1)
		tokens := make([]int32, len(prompt))
		for i := range prompt {
			prompt[i] = 1 + (17*i+tail)%61
			tokens[i] = int32(prompt[i])
		}
		seq := b.NewSequenceForPrompt(prompt)
		active := []gpudecode.BatchSequence{seq}
		for _, n := range []int{0, header - 1, len(prompt) - 1, len(prompt)} {
			if _, _, err := b.prefill(active, [][]int32{tokens[:len(tokens)-1]}, prefillCache, prompt[:n]); err == nil || seq.Len() != 0 {
				t.Fatalf("accepted replay at %d", n)
			}
		}
		if _, _, err := b.prefill(active, [][]int32{tokens[:len(tokens)-1]}, prefillCache, prompt[:header]); err != nil {
			t.Fatal(err)
		}
		want, err := b.Logits(active, tokens[len(tokens)-1:])
		if err != nil {
			t.Fatal(err)
		}
		seq.Release()
		replay := b.NewSequenceForPrompt(prompt)
		if replay.Len() != header {
			t.Fatalf("cached %d, want %d", replay.Len(), header)
		}
		active[0] = replay
		if err := b.prefillBatchCache(active, [][]int32{tokens[header : len(tokens)-1]}); err != nil {
			t.Fatal(err)
		}
		got, err := b.Logits(active, tokens[len(tokens)-1:])
		if err != nil {
			t.Fatal(err)
		}
		checkMixedLogits(t, got, want)
		got.Free()
		want.Free()
		replay.Release()
	}
}

func TestDensePromptGroupSampling(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	dec, err := NewBatchedMetalFromGGUF(batchPrefixFixture(t, "qwen35", 128), 4, 128, WithMetalKVPoolTokens(512))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	b.sampleRowLimit = 64
	for _, biased := range []bool{false, true} {
		func() {
			var requests []*scheduledBatchRequest
			var active, reference []gpudecode.BatchSequence
			for _, ids := range [][]int{{4, 7, 9}, {12, 14, 18, 1, 6}} {
				s, ref := b.NewSequence(), b.NewSequence()
				defer s.Release()
				defer ref.Release()
				active = append(active, s)
				reference = append(reference, ref)
				requests = append(requests, &scheduledBatchRequest{ctx: t.Context(), seq: s, history: ids, promptLen: len(ids), end: len(ids) + 2, logprobs: -1, stream: &BatchStream{tokens: make(chan BatchToken, 2)}})
			}
			step := batchIteration{mixed: b}
			step.build(requests, 64, 64, 32, true, false, 128)
			if !step.sampleBatch {
				t.Fatal("did not select complete prompts")
			}
			want, err := b.Prefill(reference, step.groups)
			if err != nil {
				t.Fatal(err)
			}
			if biased {
				want[1] = (want[1] + 1) % 128
				requests[1].logprobs = 2
				requests[1].logitBias = map[int]float32{int(want[1]): 100}
			}
			if err := step.execute(b, b, false, SpeculativeOff); err != nil {
				t.Fatal(err)
			}
			if step.metrics.Generated != 2 || step.metrics.PrefillTokens != 6 {
				t.Fatalf("wrong accounting: %+v", step.metrics)
			}
			for i, r := range requests {
				if r.pos != r.promptLen || r.seq.Len() != r.pos || len(r.stream.tokens) != 1 {
					t.Fatalf("wrong advancement at %d", i)
				}
				got := <-r.stream.tokens
				if got.ID != int(want[i]) || biased && i == 1 && len(got.Logprobs) != 3 {
					t.Fatalf("row %d: got %+v, want %d", i, got, want[i])
				}
			}
			got, err := b.Logits(active, want)
			if err != nil {
				t.Fatal(err)
			}
			defer got.Free()
			next, err := b.Logits(reference, want)
			if err != nil {
				t.Fatal(err)
			}
			defer next.Free()
			checkMixedLogits(t, got, next)
		}()
	}
}

// Compare active stream scores after every mixed step. Independently
// prefill the incoming prompt and compare its first two predictions.
func TestQwen3MixedPromptScores(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN3_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_QWEN3_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 10, 512)
	if !b.qwen3PromptPeers() {
		t.Fatal("requires mapped Qwen3 Q4_K")
	}
	for active := 1; active <= 4; active++ {
		t.Run(fmt.Sprint(active), func(t *testing.T) {
			mixed, reference := make([]gpudecode.BatchSequence, active+1), make([]gpudecode.BatchSequence, active+1)
			for i := range mixed {
				mixed[i], reference[i] = b.NewSequence(), b.NewSequence()
				defer mixed[i].Release()
				defer reference[i].Release()
			}
			prompt := make([]int32, 256)
			for i := range prompt {
				prompt[i] = int32(1000 + (17*i+active*301)%8192)
			}
			if err := b.prefillBatchCache(reference[active:], [][]int32{prompt}); err != nil {
				t.Fatal(err)
			}
			ids := make([]int32, active)
			groups := make([][]int32, len(mixed))
			for pos := 0; pos < len(prompt); {
				for i := range ids {
					ids[i] = int32(2000 + 100*i + pos)
					groups[i] = ids[i : i+1]
				}
				n := min(len(prompt)-pos, b.mixedPromptRows(active, 32, len(prompt)-pos))
				groups[active] = prompt[pos : pos+n]
				_, scores, err := b.mixedStep(mixed, groups, active, false)
				if err != nil {
					t.Fatal(err)
				}
				width := scores.Cols()
				got := make([]float32, active*width)
				err = scores.DownloadF32(got)
				scores.Free()
				if err != nil {
					t.Fatal(err)
				}
				want := batchLogits(t, b, reference[:active], ids)
				for i := range ids {
					checkMLX4Distribution(t, got[i*width:][:width], want[i*width:][:width], pos, i)
				}
				pos += n
			}
			for _, token := range []int32{13, 17} {
				got := readPagedLogits(t, b, mixed[active], token)
				want := readPagedLogits(t, b, reference[active], token)
				checkMLX4Distribution(t, got, want, len(prompt), int(token))
			}
		})
	}
}

// Compare both emitted rows with the old mixed prefill followed by
// grouped decode. Also check the active stream's next row and replay.
func TestLiveDensePromptScores(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 4, 512)
	if b.denseSampleRows == 0 {
		t.Skip("requires mapped dense prompt scoring")
	}
	checkLivePromptScores(t, b, 3)
}

func TestLiveMLXPromptScores(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN35_9B")
	}
	b := openQwen35MLXBatch(t, path, 4)
	if !b.mlx4PromptPeers {
		t.Fatal("requires mapped Qwen3.5-9B MLX4")
	}
	checkLivePromptScores(t, b, 2)
}

func checkLivePromptScores(t *testing.T, b *batchedMetalDecoder, first int) {
	t.Helper()
	for _, pos := range []int{0, 128} {
		for rows := first; rows <= 7; rows++ {
			t.Run(fmt.Sprintf("prefix=%d/rows=%d", pos, rows), func(t *testing.T) {
				checkLiveDensePrompt(t, b, pos, rows, false)
			})
		}
	}
	t.Run("greedy incoming", func(t *testing.T) {
		checkLiveDensePrompt(t, b, 32, 5, true)
	})
}

func checkLiveDensePrompt(t *testing.T, b *batchedMetalDecoder, pos, rows int, greedyIncoming bool) {
	t.Helper()
	prompt := make([]int, pos+rows)
	suffix := make([]int32, rows)
	for i := range prompt {
		prompt[i] = 1000 + 100*rows + i
		if greedyIncoming {
			prompt[i] += 3000
		}
		if i >= pos {
			suffix[i-pos] = int32(prompt[i])
		}
	}
	if pos > 0 {
		primeDenseHeader(t, b, prompt[:pos])
	}
	live := []int32{21, 22, 23, 24, 25, 26, 27, 28}
	reserve := func() []gpudecode.BatchSequence {
		pair := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequenceForPrompt(prompt)}
		if pair[1].Len() != pos {
			t.Fatalf("restored %d rows, want %d", pair[1].Len(), pos)
		}
		if err := b.prefillBatchCache(pair[:1], [][]int32{live}); err != nil {
			t.Fatal(err)
		}
		return pair
	}
	ref := reserve()
	defer ref[0].Release()
	defer ref[1].Release()
	_, scores, err := b.mixedStep(ref, [][]int32{{29}, suffix[:rows-1]}, 1, false)
	if err != nil {
		t.Fatal(err)
	}
	width := scores.Cols()
	wantLive := make([]float32, width)
	err = scores.DownloadF32(wantLive)
	scores.Free()
	if err != nil {
		t.Fatal(err)
	}
	want := batchLogits(t, b, ref, []int32{30, suffix[rows-1]})

	pair := reserve()
	defer pair[0].Release()
	probes := [2]prefixProbeSampler{}
	request := func(i int, history []int) *scheduledBatchRequest {
		r := &scheduledBatchRequest{ctx: t.Context(), seq: pair[i], pos: pair[i].Len(), history: history,
			promptLen: len(history), end: len(history) + 3, reusePrompt: true, logprobs: -1, sampler: &probes[i],
			stream: &BatchStream{tokens: make(chan BatchToken, 1)}}
		return r
	}
	active := request(0, []int{21, 22, 23, 24, 25, 26, 27, 28, 29})
	active.promptLen, active.lastToken, active.promptRemembered = len(live), time.Now(), true
	incoming := request(1, prompt)
	if greedyIncoming {
		// Only the live client needs logits. Its sampler must still run.
		incoming.sampler = nil
	}
	incoming.stream.cached.Store(int64(pos))
	step := batchIteration{mixed: b}
	if b.model.qwen35 != nil {
		step.checkpointSpacing = qwenPromptCheckpointTokens
	}
	step.build([]*scheduledBatchRequest{incoming, active}, 128, 128, 32, true, true, 512)
	if !step.sampleBatch {
		t.Fatal("expected combined scoring")
	}
	if err := step.execute(b, b, false, SpeculativeOff); err != nil {
		t.Fatal(err)
	}
	if step.metrics.Generated != 2 || step.metrics.PrefillTokens != uint64(rows-1) || active.pos != 9 || incoming.pos != len(prompt) {
		t.Fatalf("positions %d and %d, metrics %+v", active.pos, incoming.pos, step.metrics)
	}
	for i, expected := range [][]float32{wantLive, want[width:]} {
		r := []*scheduledBatchRequest{active, incoming}[i]
		if len(r.stream.tokens) != 1 || (<-r.stream.tokens).ID != slices.Index(expected, slices.Max(expected)) {
			t.Fatalf("wrong emitted token for client %d", i)
		}
		if i == 1 && greedyIncoming {
			continue
		}
		if len(probes[i].logits) != width {
			t.Fatal("missing sampled scores")
		}
		got := make([]float32, width)
		for j, x := range probes[i].logits {
			got[j] = float32(x)
		}
		checkMLX4Distribution(t, got, expected, pos, i)
	}
	checkMLX4Distribution(t, readPagedLogits(t, b, pair[0], 30), want[:width], pos, 2)
	pair[1].(promptBatchSequence).RememberConsumed(prompt)
	pair[1].Release()
	replay := b.NewSequenceForPrompt(prompt)
	defer replay.Release()
	if replay.Len() != len(prompt)-1 {
		t.Fatalf("replayed %d rows", replay.Len())
	}
	checkMLX4Distribution(t, readPagedLogits(t, b, replay, suffix[rows-1]), want[width:], pos, 3)
}
