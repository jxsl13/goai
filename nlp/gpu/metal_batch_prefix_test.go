//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type prefixProbeDecoder struct {
	*batchedMetalDecoder
	prefilled int
	admit     <-chan struct{}
}

func (d *prefixProbeDecoder) NewSequenceForPrompt(prompt []int) gpudecode.BatchSequence {
	if d.admit != nil {
		<-d.admit
	}
	return d.batchedMetalDecoder.NewSequenceForPrompt(prompt)
}

func (d *prefixProbeDecoder) NewSequence() gpudecode.BatchSequence {
	if d.admit != nil {
		<-d.admit
	}
	return d.batchedMetalDecoder.NewSequence()
}

func (d *prefixProbeDecoder) prefillBatchCache(active []gpudecode.BatchSequence, prompts [][]int32) error {
	for _, prompt := range prompts {
		d.prefilled += len(prompt)
	}
	return d.batchedMetalDecoder.prefillBatchCache(active, prompts)
}

func (d *prefixProbeDecoder) mixedStep(active []gpudecode.BatchSequence, groups [][]int32, decodeRows int, greedy bool) ([]int32, gpudecode.BatchLogits, error) {
	for _, prompt := range groups[decodeRows:] {
		d.prefilled += len(prompt)
	}
	return d.batchedMetalDecoder.mixedStep(active, groups, decodeRows, greedy)
}

type prefixProbeSampler struct {
	nlp.Sampler
	logits []float64
}

func (s *prefixProbeSampler) SampleWithHistory(logits []float64, history []int) int {
	s.logits = slices.Clone(logits)
	return s.Sampler.SampleWithHistory(logits, history)
}

func batchPrefixFixture(t *testing.T, arch string, ctxSize int) *gguf.RawFileHandle {
	t.Helper()
	if arch == "llama" {
		return mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 1,
			Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	}
	path := testutil.WriteQwen35GGUF
	if arch == "qwen35moe" {
		path = testutil.WriteQwen35MoEGGUF
	}
	raw, err := gguf.OpenRawModel(path(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	raw.Metadata[arch+".context_length"] = uint32(ctxSize)
	return raw
}

func TestMetalSchedulerReusesIdleSlotPrefixes(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			const ctxSize = 160
			raw := batchPrefixFixture(t, arch, ctxSize)
			open := func(reuse bool) (*BatchScheduler, *prefixProbeDecoder) {
				t.Helper()
				dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, ctxSize)
				if err != nil {
					t.Fatal(err)
				}
				probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
				scheduler, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: reuse})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				t.Cleanup(scheduler.Close)
				return scheduler, probe
			}
			warm, probe := open(true)
			cold, _ := open(false)
			run := func(s *BatchScheduler, prompt []int) (int, int, []float64) {
				t.Helper()
				sampler := &prefixProbeSampler{}
				ctx := context.Background()
				stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
				if err != nil {
					t.Fatal(err)
				}
				token, err := stream.Next(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if _, err = stream.Next(ctx); err != io.EOF {
					t.Fatalf("stream finished with %v", err)
				}
				return token, stream.CachedPromptTokens(), sampler.logits
			}
			initial := []int{8, 30, 11, 37, 21, 22, 38, 17, 25, 30, 31, 10}
			extended := slices.Clone(initial)
			for i := range 100 {
				extended = append(extended, 7+(i*3)%37)
			}
			diverging := append(slices.Clone(initial[:3]), 19, 53, 14)
			cachedOnDivergence := 0
			if arch == "llama" {
				cachedOnDivergence = 3
			}
			for i, tc := range []struct {
				prompt []int
				hit    int
			}{
				{initial, 0}, {initial, len(initial) - 1}, {extended, len(initial)},
				{diverging, cachedOnDivergence},
			} {
				prefilled := probe.prefilled
				got, reused, a := run(warm, tc.prompt)
				want, _, b := run(cold, tc.prompt)
				if reused != tc.hit || probe.prefilled-prefilled != len(tc.prompt)-1-tc.hit {
					t.Fatalf("turn %d: reused %d, prefilled %d, want %d and %d",
						i, reused, probe.prefilled-prefilled, tc.hit, len(tc.prompt)-1-tc.hit)
				}
				if got != want || len(a) == 0 || len(a) != len(b) {
					t.Fatalf("turn %d: tokens %d and %d, logits lengths %d and %d", i, got, want, len(a), len(b))
				}
				for j := range a {
					if !(math.Abs(a[j]-b[j]) <= 0.008*max(1, math.Abs(b[j]))) {
						t.Fatalf("turn %d logit %d: warm %g, cold %g", i, j, a[j], b[j])
					}
				}
			}
		})
	}
}

func TestQwenSlotRestoreUsesSavedConvolutionWindow(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewBatchedQuantMetalFromGGUF(raw, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close()
	b := d.(*batchedMetalDecoder)
	prompt := []int{5, 9, 2, 16, 8, 3, 29, 11}
	prefix := []int32{5, 9, 2, 16, 8, 3, 29}
	read := func(seq gpudecode.BatchSequence) []float32 {
		t.Helper()
		logits, err := b.Logits([]gpudecode.BatchSequence{seq}, []int32{11})
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		out := make([]float32, logits.Cols())
		if err := logits.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		seq.(*metalBatchSequence).RememberConsumed(prompt)
		seq.Release()
		return out
	}
	seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{prefix}); err != nil {
		t.Fatal(err)
	}
	seq.RememberPrompt(prompt[:len(prompt)-1])
	otherPrompt := []int{41, 12, 31, 16}
	other := b.NewSequenceForPrompt(otherPrompt).(*metalBatchSequence)
	if _, err := b.Prefill([]gpudecode.BatchSequence{other}, [][]int32{{41, 12, 31}}); err != nil {
		t.Fatal(err)
	}
	other.RememberPrompt(otherPrompt[:len(otherPrompt)-1])
	other.RememberConsumed(otherPrompt[:len(otherPrompt)-1])
	other.Release()
	want := read(seq)
	restore := func() []float32 {
		t.Helper()
		next := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		if next.slot != seq.slot || next.Len() != len(prefix) {
			t.Fatal("did not restore the idle slot checkpoint")
		}
		return read(next)
	}
	compare := func(a []float32) error {
		for i, v := range a {
			if !(math.Abs(float64(v-want[i])) <= 1e-6) {
				return errors.New("restored logits differ")
			}
		}
		return nil
	}
	if err := compare(restore()); err != nil {
		t.Fatal(err)
	}
	checkpoint := &b.prefixes[seq.slot].state
	data := make([]float32, checkpoint.n)
	if err := checkpoint.b.DownloadF32(data); err != nil {
		t.Fatal(err)
	}
	state, window := b.model.qwen35.checkpointSizes()
	for i := state; i < state+window; i++ {
		data[i] = 0.5
	}
	if err := checkpoint.b.UploadF32(data); err != nil {
		t.Fatal(err)
	}
	if compare(restore()) == nil {
		t.Fatal("corrupting the saved convolution window did not change the logits")
	}
}

func TestMetalSchedulerPrefillsConcurrentPrefixOnce(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, tc := range []struct {
		name, arch string
		poolBytes  int64
	}{
		{"llama", "llama", 0}, {"qwen35", "qwen35", 0},
		{"llama-paged", "llama", 32 << 20}, {"qwen35-paged", "qwen35", 32 << 20},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.poolBytes != 0 && !(metal.Backend{}).PagedF16KVAvailable() {
				t.Skip("requires Metal tier-2 argument buffers")
			}
			const ctxSize = 160
			raw := batchPrefixFixture(t, tc.arch, ctxSize)

			type result struct {
				token, cached int
				logits        []float64
			}
			read := func(stream *BatchStream, sampler *prefixProbeSampler) result {
				t.Helper()
				ctx := context.Background()
				token, err := stream.Next(ctx)
				if err != nil {
					t.Fatal(err)
				}
				if _, err := stream.Next(ctx); err != io.EOF {
					t.Fatalf("stream finished with %v", err)
				}
				return result{token, stream.CachedPromptTokens(), sampler.logits}
			}
			const shared = 64
			prefix := make([]int, shared)
			for i := range prefix {
				prefix[i] = 5 + i*7%37
			}
			prompts := [][]int{
				append(slices.Clone(prefix), 11, 37, 4, 6),
				append(slices.Clone(prefix), 24, 13, 30, 7, 11),
				append(slices.Clone(prefix[:shared/2]), 42, 27, 21),
			}
			extended := append(slices.Clone(prompts[0]), 11, 18, 19, 20)
			run := func(reuse bool) ([]result, BatchMetrics) {
				t.Helper()
				dec, err := NewBatchedQuantMetalFromGGUF(raw, len(prompts), ctxSize, WithMetalKVPoolBytes(tc.poolBytes))
				if err != nil {
					t.Fatal(err)
				}
				gate := make(chan struct{})
				var release sync.Once
				probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder), admit: gate}
				s, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: reuse, TokenBudget: 48})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				defer s.Close()
				defer release.Do(func() { close(gate) })
				ctx := context.Background()
				streams := make([]*BatchStream, len(prompts))
				samplers := make([]prefixProbeSampler, len(prompts))
				for i, prompt := range prompts {
					streams[i], err = s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: &samplers[i]})
					if err != nil {
						t.Fatal(err)
					}
				}
				release.Do(func() { close(gate) })
				var out []result
				for i, stream := range streams {
					out = append(out, read(stream, &samplers[i]))
				}
				before := probe.prefilled
				sampler := &prefixProbeSampler{}
				stream, err := s.Submit(ctx, BatchRequest{Prompt: extended, MaxNew: 1, Sampler: sampler})
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, read(stream, sampler))
				want := len(extended) - 1
				if reuse {
					want -= out[len(out)-1].cached
				}
				if probe.prefilled-before != want {
					t.Fatalf("extension prefilled %d, want %d", probe.prefilled-before, want)
				}
				// Arrive after the original requests have finished. None of their
				// private tails match, so a recurrent decoder needs the fork state.
				sampler = &prefixProbeSampler{}
				late := append(slices.Clone(prefix), 21, 3, 7)
				stream, err = s.Submit(ctx, BatchRequest{Prompt: late, MaxNew: 1, Sampler: sampler})
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, read(stream, sampler))
				s.Close()
				if s.Metrics().PrefillTokens != uint64(probe.prefilled) {
					t.Fatalf("metrics reported %d prefilled tokens, recorder received %d", s.Metrics().PrefillTokens, probe.prefilled)
				}
				return out, s.Metrics()
			}
			warm, warmMetrics := run(true)
			cold, coldMetrics := run(false)
			if warm[0].cached != 0 || warm[1].cached != shared || warm[2].cached != shared/2 || warm[3].cached != len(prompts[0]) {
				t.Fatalf("cached prefix lengths are %d, %d, %d, %d", warm[0].cached, warm[1].cached, warm[2].cached, warm[3].cached)
			}
			if warm[4].cached != shared || cold[4].cached != 0 {
				t.Fatalf("late request reused %d warm and %d cold tokens", warm[4].cached, cold[4].cached)
			}
			wantSaved := uint64(shared + shared/2 + len(prompts[0]) + shared)
			if warmMetrics.PrefixCacheHits != 4 || warmMetrics.PrefillTokensReused != wantSaved ||
				coldMetrics.PrefillTokens-warmMetrics.PrefillTokens != wantSaved {
				t.Fatalf("warm metrics %v, cold metrics %v, want %d tokens saved", warmMetrics, coldMetrics, wantSaved)
			}
			for i, a := range warm {
				b := cold[i]
				if a.token != b.token || len(a.logits) == 0 || len(a.logits) != len(b.logits) {
					t.Fatalf("request %d tokens %d and %d, logits lengths %d and %d", i, a.token, b.token, len(a.logits), len(b.logits))
				}
				for j, v := range a.logits {
					if !(math.Abs(v-b.logits[j]) <= 0.008*max(1, math.Abs(b.logits[j]))) {
						t.Fatalf("request %d logit %d: warm %g, cold %g", i, j, v, b.logits[j])
					}
				}
			}
		})
	}
}

func TestMetalPromptForkCopiesExactState(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			const contextSize, length = 128, 64
			raw := batchPrefixFixture(t, arch, contextSize)
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 5, contextSize)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			source := b.NewSequence().(*metalBatchSequence)
			copied := b.NewSequence().(*metalBatchSequence)
			corrupt := b.NewSequence().(*metalBatchSequence)
			cold := b.NewSequence().(*metalBatchSequence)
			other := b.NewSequence().(*metalBatchSequence)
			prompt, different := make([]int32, length), make([]int32, length)
			for i := range prompt {
				prompt[i], different[i] = int32(7+i*3%37), int32(13+i*11%31)
			}
			for _, seq := range []*metalBatchSequence{source, cold, other} {
				input := prompt
				if seq == other {
					input = different
				}
				if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{input}); err != nil {
					t.Fatal(err)
				}
			}
			if err := b.forkPromptPrefixes([]promptPrefixFork{{source, copied, length}, {source, corrupt, length}}); err != nil {
				t.Fatal(err)
			}
			d := b.model
			r, err := d.ops.newRecorder()
			if err != nil {
				t.Fatal(err)
			}
			defer r.Free()
			for _, layer := range d.blocks {
				if d.qwen35 != nil {
					if layer.dnet == nil {
						continue
					}
					_, n := d.qwen35.checkpointSizes()
					history := layer.dnet.history[0]
					if err := r.Blit(history, other.slot*n, history, corrupt.slot*n, n); err != nil {
						t.Fatal(err)
					}
				} else {
					// Substitute a different 32-token KV block.
					from, to := other.slot*d.maxLen*d.kvDim, corrupt.slot*d.maxLen*d.kvDim
					for _, kv := range []buffer{layer.kC, layer.vC} {
						if err := r.Blit(kv, from, kv, to, sharedPromptBlock*d.kvDim); err != nil {
							t.Fatal(err)
						}
					}
				}
			}
			if err := r.Finish(); err != nil {
				t.Fatal(err)
			}
			logits, err := b.Logits([]gpudecode.BatchSequence{copied, cold, corrupt}, []int32{15, 15, 15})
			if err != nil {
				t.Fatal(err)
			}
			defer logits.Free()
			n := logits.Cols()
			values := make([]float32, 3*n)
			if err := logits.DownloadF32(values); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(values[:n], values[n:2*n]) {
				t.Fatal("copied prefix differs from cold prefill with identical chunk geometry")
			}
			for i, v := range values[n : 2*n] {
				if math.Abs(float64(v-values[2*n+i])) > 1e-5 {
					return
				}
			}
			t.Fatal("corrupting copied prefix state did not change logits")
		})
	}
}

func TestMetalQwenReusesEarlierIdleCheckpoint(t *testing.T) {
	checkMetalQwenIdleCheckpoint(t, qwenPromptCheckpointTokens, 0)
}

func TestMetalQwenReusesTerminalPageCheckpoint(t *testing.T) {
	const checkpoint = qwenPromptCheckpointTokens + sharedPromptBlock
	t.Run("contiguous", func(t *testing.T) { checkMetalQwenIdleCheckpoint(t, checkpoint, 0) })
	t.Run("paged", func(t *testing.T) { checkMetalQwenIdleCheckpoint(t, checkpoint, 0, WithMetalKVPoolBytes(32<<20)) })
}

func TestMetalQwenCheckpointSpacing(t *testing.T) {
	// A 65-token minimum rounds to 96. Both requests extend well
	// past that checkpoint and diverge before the last complete page.
	t.Run("contiguous", func(t *testing.T) { checkMetalQwenIdleCheckpoint(t, 96, 65) })
	t.Run("paged", func(t *testing.T) { checkMetalQwenIdleCheckpoint(t, 96, 65, WithMetalKVPoolBytes(32<<20)) })
}

func checkMetalQwenIdleCheckpoint(t *testing.T, checkpoint, spacing int, options ...MetalBatchOption) {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize = 640
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	open := func(reuse bool) (*BatchScheduler, *prefixProbeDecoder) {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, ctxSize, options...)
		if err != nil {
			t.Fatal(err)
		}
		probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
		cfg := BatchSchedulerConfig{ReusePrompt: reuse, CheckpointInterval: spacing}
		if spacing > 0 && !reuse {
			// Compare identical projection widths on the cold path.
			cfg.PrefillBatch = checkpoint
		}
		scheduler, err := NewBatchScheduler(probe, cfg)
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		t.Cleanup(scheduler.Close)
		return scheduler, probe
	}
	run := func(s *BatchScheduler, prompt []int) (int, int, []float64) {
		t.Helper()
		ctx := context.Background()
		sampler := &prefixProbeSampler{}
		stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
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
		return token, stream.CachedPromptTokens(), sampler.logits
	}
	prefix := make([]int, checkpoint+5)
	for i := range prefix {
		prefix[i] = 4 + i*13%37
	}
	warm, probe := open(true)
	cold, _ := open(false)
	makePrompt := func(tail ...int) []int {
		prompt := append(slices.Clone(prefix), tail...)
		if spacing > 0 {
			prompt = append(prompt, make([]int, checkpoint+2*sharedPromptBlock+1-len(prompt))...)
		}
		return prompt
	}
	run(warm, makePrompt(11, 12, 21, 17))
	for _, tail := range [][]int{{24, 15, 32, 41}, {28, 17, 7}} {
		prompt := makePrompt(tail...)
		before := probe.prefilled
		got, reused, a := run(warm, prompt)
		want, _, b := run(cold, prompt)
		prefilled := probe.prefilled - before
		if reused != checkpoint || prefilled != len(prompt)-1-reused {
			t.Fatalf("reused %d and prefilled %d, want checkpoint %d and suffix %d",
				reused, prefilled, checkpoint, len(prompt)-1-checkpoint)
		}
		if got != want || len(a) == 0 || !slices.Equal(a, b) {
			t.Fatalf("checkpoint and cold prefill diverged: tokens %d and %d", got, want)
		}
	}
}

func TestMetalPagedQwenRetainsSharedCheckpointAcrossShortPrompts(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize = qwenPromptCheckpointTokens + 64
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	decoder, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, WithMetalKVPoolBytes(32<<20))
	if err != nil {
		t.Fatal(err)
	}
	defer decoder.Close()
	b := decoder.(*batchedMetalDecoder)
	// Give this small fixture room for just two recurrent checkpoints.
	reserved := metalPrefixCheckpointBytes - 2*b.model.qwen35StateFloats()*4
	b.checkpointBytes += reserved
	defer func() { b.checkpointBytes -= reserved }()

	long := make([]int, qwenPromptCheckpointTokens+1)
	tokens := make([]int32, len(long)-1)
	for i := range long {
		long[i] = 7 + i%29
		if i < len(tokens) {
			tokens[i] = int32(long[i])
		}
	}
	first := b.NewSequenceForPrompt(long).(*metalBatchSequence)
	if _, err := b.Prefill([]gpudecode.BatchSequence{first}, [][]int32{tokens}); err != nil {
		t.Fatal(err)
	}
	first.RememberPrompt(long[:len(tokens)])
	first.RememberConsumed(long[:len(tokens)])
	first.Release()
	if count := b.paged.states.Len(); count != 1 {
		t.Fatalf("cached %d shared checkpoints, want 1", count)
	}

	for _, seed := range []int{41, 52} {
		short := []int{seed, seed + 1, seed + 2}
		seq := b.NewSequence().(*metalBatchSequence)
		defer seq.Release()
		if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{{int32(seed), int32(seed + 1)}}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(short[:2])
	}
	reused := b.NewSequenceForPrompt(long)
	if reused == nil {
		t.Fatal("could not reserve the long prompt slot")
	}
	defer reused.Release()
	if got := reused.Len(); got != len(tokens) {
		t.Fatalf("short prompts left %d reusable long-prefix tokens, want %d", got, len(tokens))
	}
}

func TestMetalContextShiftRetainsPrefix(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize = 128
	for _, tc := range []struct {
		name, arch string
		pool       int64
		reuse      bool
		retained   int
	}{
		{"contiguous", "llama", 0, false, 65},
		{"private page", "llama", 32 << 20, false, 65},
		{"published page", "llama", 32 << 20, true, 64},
		{"recurrent paged", "qwen35", 32 << 20, false, 64},
		{"recurrent contiguous", "qwen35", 0, false, 64},
		{"recurrent cached", "qwen35", 32 << 20, true, 64},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := batchPrefixFixture(t, tc.arch, ctxSize)
			run := func(prompt []int, count int, shift *ContextShift) ([]int, []float64, int) {
				t.Helper()
				dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, ctxSize, WithMetalKVPoolBytes(tc.pool))
				if err != nil {
					t.Fatal(err)
				}
				probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
				sch, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: tc.reuse})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				defer sch.Close()
				ctx := context.Background()
				sampler := &prefixProbeSampler{}
				stream, err := sch.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: count, Sampler: sampler, ContextShift: shift})
				if err != nil {
					t.Fatal(err)
				}
				var out []int
				for range count {
					token, err := stream.Next(ctx)
					if err != nil {
						t.Fatal(err)
					}
					out = append(out, token)
				}
				if _, err := stream.Next(ctx); err != io.EOF {
					t.Fatal(err)
				}
				if shift != nil && stream.ContextShifts() != 3 {
					t.Fatalf("shifts %d", stream.ContextShifts())
				}
				return out, sampler.logits, probe.prefilled
			}
			prompt := make([]int, 100)
			for i := range prompt {
				prompt[i] = 5 + i*7%37
			}
			out, got, prefilled := run(prompt, 91, &ContextShift{Keep: 65, Discard: 31})
			if want := 99 + 3*(96-tc.retained); prefilled != want {
				t.Fatalf("prefilled %d, want %d", prefilled, want)
			}
			kept := slices.Clone(prompt)
			for _, token := range out[:90] {
				kept = append(kept, token)
				if len(kept) == ctxSize {
					kept = slices.Delete(kept, 65, 96)
				}
			}
			want, ref, _ := run(kept, 1, nil)
			if out[90] != want[0] || len(got) == 0 || len(got) != len(ref) {
				t.Fatalf("shifted token %d, fresh %d", out[90], want[0])
			}
			for i, v := range got {
				if !(math.Abs(v-ref[i]) <= .008*max(1, math.Abs(ref[i]))) {
					t.Fatalf("logit %d: shifted %g fresh %g", i, v, ref[i])
				}
			}
		})
	}
}

func TestMetalShiftCheckpointLifetime(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize = 128
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	for _, exit := range []string{"release", "invalidate", "close"} {
		t.Run(exit, func(t *testing.T) {
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, ctxSize, WithMetalKVPoolBytes(32<<20))
			if err != nil {
				t.Fatal(err)
			}
			b := dec.(*batchedMetalDecoder)
			defer b.Close()
			seq := b.NewSequence().(*metalBatchSequence)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{make([]int32, 64)}); err != nil {
				t.Fatal(err)
			}
			b.checkpointBytes = metalPrefixCheckpointBytes
			seq.rememberShiftState()
			if seq.retainPrefix(64) != 0 || seq.shiftState.state.b != nil {
				t.Fatal("retained a prefix without checkpoint space")
			}
			b.checkpointBytes = 0
			seq.rememberShiftState()
			used := b.checkpointBytes
			seq.rememberShiftState()
			if used == 0 || b.checkpointBytes != used || len(b.paged.byHash) != 0 {
				t.Fatal("checkpoint missing, repeated or published")
			}
			switch exit {
			case "release":
				seq.Release()
			case "invalidate":
				b.invalidateRecurrent(1)
			case "close":
				b.Close()
			}
			if b.checkpointBytes != 0 || seq.shiftState.state.b != nil {
				t.Fatal("request checkpoint leaked")
			}
		})
	}
}

func TestMetalPagedQwenRestoresRecycledState(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const limit = 128
	raw := batchPrefixFixture(t, "qwen35", limit)
	decoder, err := NewBatchedQuantMetalFromGGUF(raw, 2, limit, WithMetalKVPoolTokens(256))
	if err != nil {
		t.Fatal(err)
	}
	defer decoder.Close()
	b := decoder.(*batchedMetalDecoder)
	reserved := metalPrefixCheckpointBytes - b.model.qwen35StateFloats()*4
	b.checkpointBytes = reserved
	defer func() { b.checkpointBytes -= reserved }()
	prefix := func(seed int) []int {
		ids := make([]int, metalKVPageTokens)
		for i := range ids {
			ids[i] = seed + i%13
		}
		return ids
	}
	a, c := prefix(3), prefix(30)
	save := func(ids []int) *metalBatchSequence {
		t.Helper()
		seq := b.NewSequenceForPrompt(append(slices.Clone(ids), 4)).(*metalBatchSequence)
		tokens := make([]int32, len(ids))
		for i, id := range ids {
			tokens[i] = int32(id)
		}
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(ids)
		return seq
	}
	first := save(a)
	original := b.paged.states.Front().Value.(*metalCachedPage)
	storage := original.state.b
	second := save(c)
	if original.state.b != nil || b.paged.states.Len() != 1 || b.paged.states.Front().Value.(*metalCachedPage).state.b != storage {
		t.Fatal("did not transfer the evicted page snapshot")
	}
	predict := func(seq gpudecode.BatchSequence) gpudecode.BatchLogits {
		t.Helper()
		out, err := b.Logits([]gpudecode.BatchSequence{seq}, []int32{4})
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	want := predict(second)
	defer want.Free()
	second.RememberConsumed(append(slices.Clone(c), 4))
	second.Release()
	first.Release()
	restored := b.NewSequenceForPrompt(append(slices.Clone(c), 5))
	if restored == nil || restored.Len() != len(c) {
		t.Fatal("missing recycled checkpoint")
	}
	defer restored.Release()
	got := predict(restored)
	defer got.Free()
	checkMixedLogits(t, got, want)
}

func TestMetalPagedQwenPrivatePromptTail(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = 128
	raw := batchPrefixFixture(t, "qwen35", limit)
	for _, format := range []string{"f16", "q8"} {
		t.Run(format, func(t *testing.T) {
			options := []MetalBatchOption{WithMetalKVPoolTokens(2 * limit)}
			if format == "q8" {
				options = append(options, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, limit, options...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			// A full checkpoint can be shared. The next 31 rows must
			// remain writable when a continuation fills their page.
			const boundary = metalKVPageTokens
			const prefix = 2*boundary - 1
			ids := make([]int, prefix+3)
			input := make([]int32, len(ids))
			for i := range ids {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			first := b.NewSequenceForPrompt(ids[:prefix+1]).(*metalBatchSequence)
			appendRows := func(s gpudecode.BatchSequence, rows []int32) {
				t.Helper()
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{rows}); err != nil {
					t.Fatal(err)
				}
			}
			appendRows(first, input[:boundary])
			first.rememberBlockPrefix(ids[:boundary], branchCheckpoint)
			appendRows(first, input[boundary:prefix])
			first.RememberPrompt(ids[:prefix])
			want := readPagedLogits(t, b, first, input[prefix])
			appendRows(first, input[prefix+1:])
			first.RememberConsumed(ids)
			// The owner has advanced past its prompt. Restore a peer
			// from the saved checkpoint without rewinding the owner.
			other := b.NewSequenceForPrompt(ids[:prefix+1]).(*metalBatchSequence)
			if other.Len() != prefix {
				t.Fatalf("live peer restored %d rows, want %d", other.Len(), prefix)
			}
			if b.paged.pages[first.slot][0] != b.paged.pages[other.slot][0] || b.paged.pages[first.slot][1] == b.paged.pages[other.slot][1] {
				t.Fatal("expected shared full page and private tail")
			}
			if !slices.Equal(readPagedLogits(t, b, other, input[prefix]), want) {
				t.Fatal("live checkpoint changed logits")
			}
			other.Release()
			// The longer request ends prefill on a full page, but the
			// checkpoint it can borrow ends one row earlier.
			extended := b.NewSequenceForPrompt(ids[:prefix+2])
			if extended.Len() != prefix {
				t.Fatalf("extended prompt restored %d rows, want %d", extended.Len(), prefix)
			}
			if !slices.Equal(readPagedLogits(t, b, extended, input[prefix]), want) {
				t.Fatal("extended prompt changed logits")
			}
			extended.Release()
			mismatch := slices.Clone(ids)
			mismatch[prefix-1]++
			branched := b.NewSequenceForPrompt(mismatch)
			if branched.Len() != boundary {
				t.Fatalf("mismatching prompt restored %d rows, want %d", branched.Len(), boundary)
			}
			branched.Release()
			first.Release()
			// A continuation can still resume the entire live state.
			continued := b.NewSequenceForPrompt(append(slices.Clone(ids), 10)).(*metalBatchSequence)
			if continued.Len() != len(ids) {
				t.Fatalf("continued at %d, want %d", continued.Len(), len(ids))
			}
			continued.RememberConsumed(ids)
			continued.Release()

			repeat := b.NewSequenceForPrompt(ids[:prefix+1])
			defer repeat.Release()
			if repeat.Len() != prefix {
				t.Fatalf("restored %d rows, want %d", repeat.Len(), prefix)
			}
			peer := b.NewSequenceForPrompt(ids)
			defer peer.Release()
			if peer.Len() != prefix {
				t.Fatalf("peer restored %d rows, want %d", peer.Len(), prefix)
			}
			if !slices.Equal(readPagedLogits(t, b, repeat, input[prefix]), want) {
				t.Fatal("restoring the private tail changed logits")
			}
			if !slices.Equal(readPagedLogits(t, b, peer, input[prefix]), want) {
				t.Fatal("borrowing a private checkpoint changed logits")
			}
		})
	}
}

func TestMetalRecurrentForkWithOneSparePage(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const page = metalKVPageTokens
	raw := batchPrefixFixture(t, "qwen35", 2*page)
	dec, err := NewBatchedMetalFromGGUF(raw, 3, 2*page, WithMetalKVPoolTokens(4*page))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	source, first, second := b.NewSequence(), b.NewSequence(), b.NewSequence()
	// The leader uses two pages. A second request already owns one.
	// Only the first follower can take a private copy of the tail.
	prompt := make([]int32, page+5)
	for i := range prompt {
		prompt[i] = int32(i%29 + 1)
	}
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{source, second}, [][]int32{prompt, {3, 5}}); err != nil {
		t.Fatal(err)
	}
	forks := []promptPrefixFork{{source, first, len(prompt)}, {source, second, len(prompt)}}
	if err := b.forkPromptPrefixes(forks); err != nil {
		t.Fatal(err)
	}
	if first.Len() != len(prompt) || second.Len() != 2 || forks[1].length != 2 || len(b.paged.free) != 0 {
		t.Fatalf("lengths %d and %d, committed %d, free pages %d", first.Len(), second.Len(), forks[1].length, len(b.paged.free))
	}
	if !slices.Equal(readPagedLogits(t, b, source, 11), readPagedLogits(t, b, first, 11)) {
		t.Fatal("fork did not restore the complete recurrent state")
	}
	got := readPagedLogits(t, b, second, 11)
	first.Release()
	source.Release()
	second.Release()
	cold := b.NewSequence()
	defer cold.Release()
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{cold}, [][]int32{{3, 5}}); err != nil {
		t.Fatal(err)
	}
	check := readPagedLogits(t, b, cold, 11)
	for i, x := range check {
		if !(math.Abs(float64(got[i]-x)) <= 0.008*max(1, math.Abs(float64(x)))) {
			t.Fatalf("fallback changed logit %d: %g, want %g", i, got[i], x)
		}
	}
}

func TestMetalRecurrentPromptChoosesLongestPeer(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = 96
	raw := batchPrefixFixture(t, "qwen35", limit)
	dec, err := NewBatchedMetalFromGGUF(raw, 3, limit, WithMetalKVPoolTokens(3*limit))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	ids := make([]int, 70)
	input := make([]int32, len(ids))
	for i := range ids {
		ids[i] = 1 + i%29
		input[i] = int32(ids[i])
	}
	// Both slots match the extension. The shorter checkpoint comes first.
	for _, n := range []int{14, 46} {
		seq := b.NewSequenceForPrompt(ids[:n+1]).(*metalBatchSequence)
		defer seq.Release()
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{input[seq.Len():n]}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(ids[:n])
	}
	extended := b.NewSequenceForPrompt(ids)
	if extended.Len() != 46 {
		t.Fatalf("restored %d rows, want longest checkpoint at 46", extended.Len())
	}
	extended.Release()
	ids[30]++
	branch := b.NewSequenceForPrompt(ids)
	defer branch.Release()
	if branch.Len() != 14 {
		t.Fatalf("restored %d rows after divergence, want 14", branch.Len())
	}
}

func TestMetalPagedQwenBranchCheckpoints(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = 96
	raw := batchPrefixFixture(t, "qwen35", limit)
	for _, format := range []string{"f16", "q8"} {
		t.Run(format, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(2 * limit)}
			if format == "q8" {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, limit, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			p := b.paged
			ids := make([]int, 70)
			input := make([]int32, len(ids))
			for i := range ids {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			leader := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			want := make(map[int][]float32)
			for _, end := range []int{32, 40, 47} {
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input[leader.Len():end]}); err != nil {
					t.Fatal(err)
				}
				leader.rememberBlockPrefix(ids[:end], branchCheckpoint)
				leader.rememberBlockPrefix(ids[:end], branchCheckpoint)
				want[end] = readPagedLogits(t, b, leader, input[end])
			}
			leader.Release()
			if p.states.Len() != 3 || p.idle.Len() != 3 {
				t.Fatalf("got %d states and %d idle pages, want three each", p.states.Len(), p.idle.Len())
			}
			check := func(end int) {
				t.Helper()
				seq := b.NewSequenceForPrompt(ids)
				defer seq.Release()
				if seq.Len() != end {
					t.Fatalf("restored %d rows, want %d", seq.Len(), end)
				}
				if !slices.Equal(readPagedLogits(t, b, seq, input[end]), want[end]) {
					t.Fatalf("checkpoint at %d changed logits", end)
				}
			}
			check(47)
			ids[46]++
			check(40)
			ids[46]--
			// Remove only the longer state, leaving its page and index hint.
			parent := metalPrefixHash(p.rootHash, ids[:32])
			entry := p.byHash[metalPrefixHash(parent, ids[32:47])]
			b.releasePrefixState(p.takeCheckpoint(entry))
			check(40)
			ids[39]++
			check(32)
		})
	}
}

func TestMetalPromptCheckpointLimit(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize = 128
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	for _, pool := range []int{0, 4 * ctxSize} {
		for _, limit := range []int{-1, 1, 2} {
			t.Run(fmt.Sprintf("pool=%d/limit=%d", pool, limit), func(t *testing.T) {
				dec, err := NewBatchedMetalFromGGUF(raw, 2, ctxSize, WithMetalKVPoolTokens(pool))
				if err != nil {
					t.Fatal(err)
				}
				defer dec.Close()
				b := dec.(*batchedMetalDecoder)
				scheduler, err := newBatchScheduler(dec, BatchSchedulerConfig{MaxCheckpoints: limit})
				if err != nil {
					t.Fatal(err)
				}
				size := b.model.qwen35StateFloats() * 4
				// Force more live fork boundaries than the periodic scheduler
				// would choose, then add a private prompt checkpoint per slot.
				for slot := range 2 {
					ids := make([]int, 98)
					input := make([]int32, len(ids))
					for i := range ids {
						ids[i] = 1 + (i+slot)%29
						input[i] = int32(ids[i])
					}
					seq := scheduler.reserve(&scheduledBatchRequest{history: ids, reusePrompt: true, stream: new(BatchStream)}).(*metalBatchSequence)
					defer seq.Release()
					for _, end := range []int{32, 64, 96, 97} {
						if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{input[seq.Len():end]}); err != nil {
							t.Fatal(err)
						}
						if end == 97 {
							seq.RememberPrompt(ids[:end])
						} else {
							seq.rememberBlockPrefix(ids[:end], branchCheckpoint)
						}
						want := (slot*max(limit, 0) + min(max(limit, 0), end/32)) * size
						if b.checkpointBytes != want {
							t.Fatalf("slot %d at %d: used %d bytes, want %d", slot, end, b.checkpointBytes, want)
						}
					}
				}
				for i, p := range b.prefixes {
					if (p.state.b != nil) != (limit > 0) {
						t.Fatalf("slot %d: private checkpoint presence differs from limit", i)
					}
					if pool == 0 && limit == 2 && (len(p.blocks) != 1 || p.blocks[0].length != 96) {
						t.Fatalf("slot %d did not retain the last block", i)
					}
				}
				if pool != 0 && limit == 2 {
					owners := [2]int{}
					for e := b.paged.states.Front(); e != nil; e = e.Next() {
						owners[e.Value.(*metalCachedPage).owner]++
					}
					if owners != [2]int{1, 1} {
						t.Fatalf("shared checkpoints per slot: %v", owners)
					}
				}
			})
		}
	}
}

func TestSingleMetalPromptCheckpointsDisabled(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewSingleMetalBatchDecoder(raw, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	scheduler, err := newBatchScheduler(dec, BatchSchedulerConfig{MaxCheckpoints: -1})
	if err != nil {
		t.Fatal(err)
	}
	ids := []int{1, 2, 3, 4}
	seq := scheduler.reserve(&scheduledBatchRequest{history: ids, reusePrompt: true, stream: new(BatchStream)})
	defer seq.Release()
	if _, err := dec.(gpudecode.BatchedLlamaPrefiller).Prefill([]gpudecode.BatchSequence{seq}, [][]int32{{1, 2, 3}}); err != nil {
		t.Fatal(err)
	}
	seq.(promptBatchSequence).RememberPrompt(ids[:3])
	if dec.(*singleDecoder).checkpoint != nil {
		t.Fatal("single slot saved a disabled prompt checkpoint")
	}
}

func TestMetalIdlePromptBudget(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = 128
	raw := batchPrefixFixture(t, "llama", limit)
	for _, format := range []string{"f16", "q8"} {
		t.Run(format, func(t *testing.T) {
			options := []MetalBatchOption{WithMetalKVPoolTokens(2 * limit)}
			if format == "q8" {
				options = append(options, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, limit, options...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			p := b.paged
			bytes := int64(32 * 64 * 4 * 2)
			if format == "q8" {
				bytes = 68 * 64 * 2
			}
			if p.layout.pageBytes != bytes {
				t.Fatalf("page size %d, want %d", p.layout.pageBytes, bytes)
			}
			scheduler, err := newBatchScheduler(dec, BatchSchedulerConfig{PromptCacheBytes: bytes})
			if err != nil {
				t.Fatal(err)
			}
			ids := make([]int, 65)
			input := make([]int32, 64)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			reserve := func() *metalBatchSequence {
				return scheduler.reserve(&scheduledBatchRequest{history: ids, reusePrompt: true, stream: new(BatchStream)}).(*metalBatchSequence)
			}
			first := reserve()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{first}, [][]int32{input}); err != nil {
				t.Fatal(err)
			}
			first.RememberPrompt(ids[:64])
			first.RememberConsumed(ids[:64])
			second := reserve()
			if second.Len() != 64 {
				t.Fatalf("live reuse %d, want 64", second.Len())
			}
			first.Release()
			if len(p.pages[second.slot]) != 2 {
				t.Fatal("evicted a live page")
			}
			second.RememberConsumed(ids[:64])
			second.Release()
			if len(p.byHash) != 1 || p.idle.Len() != 1 {
				t.Fatalf("cached %d pages, %d idle", len(p.byHash), p.idle.Len())
			}
			third := reserve()
			if third.Len() != 32 {
				t.Fatalf("idle reuse %d, want 32", third.Len())
			}
			third.Release()
			b.trimPromptCache(0)
			if len(p.byHash) != 0 || len(p.free) != len(p.refs) {
				t.Fatal("disabled cache retained pages")
			}
		})
	}
}

func TestMetalContiguousPromptBudget(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, single := range []bool{false, true} {
		t.Run(fmt.Sprintf("single=%t", single), func(t *testing.T) {
			var d gpudecode.BatchedLlama
			var err error
			if single {
				d, err = NewSingleMetalBatchDecoder(raw, 128)
			} else {
				d, err = NewBatchedMetalFromGGUF(raw, 1, 128)
			}
			if err != nil {
				t.Fatal(err)
			}
			defer d.Close()
			for _, tc := range []struct {
				limit  int64
				rewind int
			}{{1, 0}, {metalPrefixCheckpointBytes, 2}} {
				s, err := newBatchScheduler(d, BatchSchedulerConfig{PromptCacheBytes: tc.limit})
				if err != nil {
					t.Fatal(err)
				}
				ids := []int{1, 2, 3, 4}
				seq := s.reserve(&scheduledBatchRequest{history: ids, reusePrompt: true, stream: new(BatchStream)})
				if _, err := d.(gpudecode.BatchedLlamaPrefiller).Prefill([]gpudecode.BatchSequence{seq}, [][]int32{{1, 2}}); err != nil {
					t.Fatal(err)
				}
				seq.(promptBatchSequence).RememberPrompt(ids[:2])
				var saved bool
				switch decoder := d.(type) {
				case *singleDecoder:
					saved = decoder.checkpoint != nil
				case *batchedMetalDecoder:
					saved = decoder.checkpointBytes > 0
				}
				if saved != (tc.rewind != 0) {
					t.Fatalf("limit %d: snapshot allocated before release = %v", tc.limit, saved)
				}
				if _, err := d.Decode([]gpudecode.BatchSequence{seq}, []int32{3}); err != nil {
					t.Fatal(err)
				}
				seq.(promptBatchSequence).RememberConsumed(ids[:3])
				seq.Release()
				// The live state can extend the consumed prefix at either
				// budget. Rewinding needs the separate checkpoint.
				next := d.(promptBatchDecoder).NewSequenceForPrompt(ids)
				if next.Len() != 3 {
					t.Fatalf("lost fixed KV: restored %d rows, want 3", next.Len())
				}
				next.(promptBatchSequence).RememberConsumed(ids[:3])
				next.Release()
				shorter := d.(promptBatchDecoder).NewSequenceForPrompt(ids[:3])
				if shorter.Len() != tc.rewind {
					t.Fatalf("limit %d: rewound %d rows, want %d", tc.limit, shorter.Len(), tc.rewind)
				}
				shorter.Release()
			}
		})
	}
}

// Give the small test model the same five-snapshot budget as Qwen3.5-9B.
type fiveCheckpointDecoder struct{ *batchedMetalDecoder }

func (*fiveCheckpointDecoder) promptCheckpointCapacity(int64) int { return 5 }

func TestMetalFixedCheckpointCapacity(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	size := int64(b.model.qwen35StateFloats()) * 4
	for _, tc := range []struct {
		budget int64
		want   int
	}{
		{size - 1, 1}, {size, 1},
		{2*size - 1, 1}, {2 * size, 2},
		{0, metalPrefixCheckpointBytes / int(size)},
		{math.MaxInt64, metalPrefixCheckpointBytes / int(size)},
	} {
		if got := b.promptCheckpointCapacity(tc.budget); got != tc.want {
			t.Errorf("budget %d: got %d positions, want %d", tc.budget, got, tc.want)
		}
	}
}

func TestMetalCheckpointCoverage(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const ctxSize = 640
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	d, err := NewBatchedMetalFromGGUF(raw, 1, ctxSize, WithMetalKVPoolTokens(2*ctxSize))
	if err != nil {
		t.Fatal(err)
	}
	b := d.(*batchedMetalDecoder)
	bytes := b.model.qwen35StateFloats() * 4
	if got := b.promptCheckpointCapacity(1); got != metalPrefixCheckpointBytes/bytes {
		t.Fatalf("capacity %d for %d bytes per state", got, bytes)
	}
	b.checkpointBytes = metalPrefixCheckpointBytes - 5*bytes
	s, err := NewBatchScheduler(&fiveCheckpointDecoder{b}, BatchSchedulerConfig{
		ReusePrompt: true, CheckpointInterval: 64, MaxCheckpoints: 32, PrefillBatch: 45,
	})
	if err != nil {
		d.Close()
		t.Fatal(err)
	}
	defer s.Close()
	run := func(ids []int) int {
		t.Helper()
		stream, err := s.Submit(t.Context(), BatchRequest{Prompt: ids, MaxNew: 1})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(t.Context()); err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(t.Context()); err != io.EOF {
			t.Fatalf("completion ended with %v", err)
		}
		return stream.CachedPromptTokens()
	}
	prompt := make([]int, 513)
	for i := range prompt {
		prompt[i] = 1 + i%29
	}
	if got := run(prompt); got != 0 {
		t.Fatalf("cold prompt reused %d", got)
	}
	b.mu.Lock()
	count, used := b.paged.states.Len(), b.checkpointBytes
	b.mu.Unlock()
	if count != 5 || used != metalPrefixCheckpointBytes {
		t.Fatalf("saved %d states, charged %d bytes", count, used)
	}
	for _, n := range []int{448, 384, 256, 128} {
		if got := run(append(slices.Clone(prompt[:n]), 42)); got != n {
			t.Fatalf("prefix %d restored %d rows", n, got)
		}
	}
}

func TestMetalIdleCheckpoint(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = 2 * metalKVPageTokens
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, tc := range []struct {
		name                      string
		q8, mismatch, evict, trim bool
	}{
		{name: "restore"},
		{name: "restore Q8", q8: true},
		{name: "different first page", mismatch: true},
		{name: "evicted page", evict: true},
		{name: "limited cache", trim: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(256)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			p := b.paged
			ids := make([]int, end+1)
			input := make([]int32, end)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			leader := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input}); err != nil {
				t.Fatal(err)
			}
			free := len(p.free)
			leader.parkPromptCheckpoint(ids[:end])
			if len(p.free) != free || b.checkpointBytes != 0 || p.states.Len() != 0 || len(p.pages[1]) != 0 || b.slots[1] != nil || b.prefixes[1].parked.length != end {
				t.Fatal("idle checkpoint allocated a snapshot, pinned pages or occupied the spare slot")
			}
			want := readPagedLogits(t, b, leader, 11)
			if tc.mismatch {
				ids[0]++
			}
			if tc.evict || tc.trim {
				leader.Release()
				if tc.evict {
					page := b.evictIdlePage(p.idle.Front())
					p.free = append(p.free, page)
				} else {
					b.trimPromptCache(2 * p.layout.pageBytes)
					if b.prefixes[1].parked.length != 0 {
						t.Fatal("cache retained the idle checkpoint above its budget")
					}
				}
			} else {
				defer leader.Release()
			}
			other := b.NewSequenceForPrompt(ids)
			if other == nil {
				t.Fatal("no slot available")
			}
			defer other.Release()
			if tc.mismatch || tc.evict || tc.trim {
				if other.Len() != 0 {
					t.Fatalf("restored %d rows from invalid state", other.Len())
				}
				return
			}
			if other.Len() != end || !slices.Equal(readPagedLogits(t, b, other, 11), want) {
				t.Fatal("reusing idle state changed the continuation")
			}
		})
	}
}

func TestMetalRepeatedIdleCheckpoint(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = 2 * metalKVPageTokens
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, name := range []string{"f16", "q8", "recorder failure", "similarity", "exact repeat", "longer history", "live budget", "one byte short"} {
		t.Run(name, func(t *testing.T) {
			// Two shared pages plus a private sampling row per active slot.
			opts := []MetalBatchOption{WithMetalKVPoolTokens(5 * metalKVPageTokens)}
			if name == "similarity" || name == "exact repeat" || name == "longer history" {
				opts = append(opts, WithMetalSlotPromptSimilarity(.1))
			}
			if name == "q8" {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 3, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, end+1)
			input := make([]int32, end)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			leader := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			defer leader.Release()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input}); err != nil {
				t.Fatal(err)
			}
			leader.parkPromptCheckpoint(ids[:end])
			want := readPagedLogits(t, b, leader, 11)
			if name == "exact repeat" || name == "longer history" {
				// Even an exact repeat must replay the last token to produce
				// fresh logits. A diverging history also needs a rewind.
				ids[end] = 11
				history := ids
				if name == "longer history" {
					readPagedLogits(t, b, leader, 12)
					history = append(slices.Clone(ids), 12)
					ids = append(ids, 13)
				}
				leader.RememberConsumed(history)
				leader.Release()
				other := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
				defer other.Release()
				if other.Len() != end || !slices.Equal(readPagedLogits(t, b, other, 11), want) {
					t.Fatal("lost the parked prefix or changed its logits")
				}
				return
			}
			if name == "live budget" || name == "one byte short" {
				// Releasing an unrelated slot must not charge the leader's live pages.
				spare := b.NewSequenceForPrompt([]int{77, 78}).(*metalBatchSequence)
				budget := b.model.promptSnapshotBytes()
				if name == "one byte short" {
					budget--
				}
				spare.setPromptLimits(&BatchSchedulerConfig{PromptCacheBytes: budget})
				spare.Release()
				if name == "one byte short" {
					if b.prefixes[1].parked.length != 0 {
						t.Fatal("retained parked state over the idle budget")
					}
					return
				}
				if b.prefixes[1].parked.length != end {
					t.Fatal("live pages evicted the parked state")
				}
			}
			start := b.model.ops.newRecorder
			if name == "recorder failure" {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("no recorder") }
			}
			one := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			b.model.ops.newRecorder = start
			defer one.Release()
			if one.Len() != end || one.cachedBlocks != 2 || !slices.Equal(readPagedLogits(t, b, one, 11), want) {
				t.Fatal("first restore changed the checkpoint")
			}
			if name == "recorder failure" {
				if one.slot != 1 {
					t.Fatal("failed copy did not fall back to the original slot")
				}
				return
			}
			if one.slot != 2 || b.prefixes[1].parked.length != end || len(b.paged.pages[1]) != 0 {
				t.Fatal("first restore consumed the checkpoint or pinned pages")
			}
			running := []pagedKVReservation{{seq: leader, tokens: end + 1}, {seq: one, tokens: end + 1}}
			if !b.canAdmitKV(running, ids, true, nil) {
				t.Fatal("admission charged the repeated prefix twice")
			}
			different := slices.Clone(ids)
			different[0]++
			if b.canAdmitKV(running, different, true, nil) || b.canAdmitKV(running, ids, false, nil) {
				t.Fatal("admission credited an ineligible checkpoint")
			}
			two := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			defer two.Release()
			if two.slot != 1 || two.Len() != end || !slices.Equal(readPagedLogits(t, b, two, 11), want) {
				t.Fatal("last free slot did not restore in place")
			}
			if len(b.paged.free) != 0 || b.checkpointBytes != 0 {
				t.Fatal("unexpected checkpoint allocation")
			}
		})
	}
}

func TestMetalIdleCheckpointAfterGeneration(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = 2 * metalKVPageTokens
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 5, 128, WithMetalKVPoolTokens(384))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	start := func(id, n int) (*metalBatchSequence, []int) {
		t.Helper()
		ids := make([]int, n+1)
		input := make([]int32, n)
		for i := range input {
			ids[i], input[i] = id, int32(id)
		}
		s := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{input}); err != nil {
			t.Fatal(err)
		}
		return s, ids[:n]
	}
	private, prompt := start(1, 7)
	private.RememberPrompt(prompt)
	private.RememberConsumed(prompt)
	private.Release()
	other, unrelated := start(6, end)
	other.RememberConsumed(unrelated)
	other.Release()
	old, history := start(2, end)
	old.RememberPrompt(history)
	recent := b.NewSequenceForPrompt(append(history, 3)).(*metalBatchSequence)
	if recent.Len() != end {
		t.Fatal("expected a shared prompt")
	}
	readPagedLogits(t, b, old, 5)
	readPagedLogits(t, b, recent, 3)
	old.RememberConsumed(append(slices.Clone(history), 5))
	old.Release()
	last := append(slices.Clone(history), 3)
	recent.RememberConsumed(last)
	recent.Release()
	leader, ids := start(4, end)
	defer leader.Release()
	before := b.checkpointBytes
	leader.parkPromptCheckpoint(ids)
	if b.prefixes[old.slot].parked.length != end || len(b.paged.pages[old.slot]) != 0 {
		t.Fatal("older generation did not yield its slot and KV page")
	}
	if before == 0 || b.checkpointBytes != before || !slices.Equal(b.prefixes[private.slot].prompt, prompt) {
		t.Fatal("private snapshot was lost or another was allocated")
	}
	if !slices.Equal(b.prefixes[other.slot].live, unrelated) {
		t.Fatal("unrelated continuation was lost")
	}
	if !slices.Equal(b.prefixes[recent.slot].live, last) {
		t.Fatal("most recent continuation was lost")
	}
	want := readPagedLogits(t, b, leader, 11)
	next := b.NewSequenceForPrompt(append(ids, 11)).(*metalBatchSequence)
	defer next.Release()
	if next.Len() != end || !slices.Equal(readPagedLogits(t, b, next, 11), want) {
		t.Fatal("recycled state changed continuation logits")
	}
}

func TestMetalQueuedRecurrentPrefix(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, tc := range []struct {
		name                string
		shared, limit, want int
		cold, q8, peer      bool
	}{
		{name: "full pages", shared: 64, want: 64},
		{name: "partial page", shared: 76, want: 76},
		{name: "partial Q8", shared: 76, want: 76, q8: true},
		{name: "private only", shared: 76, limit: 1},
		{name: "cold follower", shared: 76, cold: true},
		{name: "short branch", shared: 17},
		{name: "decode peer", shared: 64, want: 64, peer: true},
		{name: "decode peer partial", shared: 76, want: 76, peer: true},
		{name: "decode peer cold", shared: 76, peer: true, cold: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(256)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			slots := 1
			if tc.peer {
				slots++
			}
			dec, err := NewBatchedMetalFromGGUF(raw, slots, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			s, err := newBatchScheduler(dec, BatchSchedulerConfig{
				ReusePrompt: true, MaxCheckpoints: tc.limit, PrefillBatch: 48,
			})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			// Fill every slot before the follower reaches the queue head.
			ctx := t.Context()
			var peer *BatchStream
			if tc.peer {
				peer, err = s.Submit(ctx, BatchRequest{Prompt: []int{41}, MaxNew: 8})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
			}
			ids := make([]int, 90)
			for i := range ids {
				ids[i] = 1 + i%29
			}
			first, err := s.Submit(ctx, BatchRequest{Prompt: ids, MaxNew: 1})
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			ids[tc.shared]++
			second, err := s.Submit(ctx, BatchRequest{Prompt: ids, MaxNew: 1, CachePrompt: new(!tc.cold)})
			go s.run()
			defer s.Close()
			if err != nil {
				t.Fatal(err)
			}
			for _, stream := range []*BatchStream{first, second} {
				if _, err := stream.Next(ctx); err != nil {
					t.Fatal(err)
				}
				if _, err := stream.Next(ctx); err != io.EOF {
					t.Fatalf("end of stream: %v", err)
				}
			}
			if peer != nil {
				for range 8 {
					if _, err := peer.Next(ctx); err != nil {
						t.Fatal(err)
					}
				}
			}
			if got := second.CachedPromptTokens(); got != tc.want {
				t.Fatalf("queued request reused %d tokens, want %d", got, tc.want)
			}
		})
	}
}

func TestMetalQueuedCheckpointBudget(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const ctxSize = 640
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	for _, tc := range []struct {
		name               string
		shared, end, limit int
		extend             bool
	}{
		{"reuse discarded private state", 96, 128, 2, false},
		{"extend private state", 108, 128, 2, true},
		{"leave room before partial end", 76, 159, 2, false},
		{"early full page", 96, 512, 32, false},
		{"early partial page", 108, 512, 32, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewBatchedMetalFromGGUF(raw, 1, ctxSize, WithMetalKVPoolTokens(3*ctxSize))
			if err != nil {
				t.Fatal(err)
			}
			b := d.(*batchedMetalDecoder)
			size := b.model.qwen35StateFloats() * 4
			reserved := metalPrefixCheckpointBytes - 5*size
			b.checkpointBytes = reserved
			s, err := newBatchScheduler(&fiveCheckpointDecoder{b}, BatchSchedulerConfig{
				ReusePrompt: true, CheckpointInterval: 64, MaxCheckpoints: tc.limit, PrefillBatch: 48,
			})
			if err != nil {
				d.Close()
				t.Fatal(err)
			}
			var streams []*BatchStream
			// The warmup leaves a private snapshot in the slot.
			for _, end := range []int{11, tc.end, tc.end, tc.end} {
				ids := make([]int, end+1)
				for i := range ids {
					ids[i] = 1 + i%29
				}
				if end != 11 {
					ids[tc.shared] += len(streams)
				} else if !tc.extend {
					ids[0]++
				}
				stream, err := s.Submit(t.Context(), BatchRequest{Prompt: ids, MaxNew: 1})
				if err != nil {
					d.Close()
					t.Fatal(err)
				}
				streams = append(streams, stream)
			}
			go s.run()
			defer s.Close()
			for i, stream := range streams {
				if _, err := stream.Next(t.Context()); err != nil {
					t.Fatal(err)
				}
				if _, err := stream.Next(t.Context()); err != io.EOF {
					t.Fatalf("end of stream: %v", err)
				}
				if got := stream.CachedPromptTokens(); i >= 2 && got != tc.shared {
					t.Errorf("request %d reused %d tokens, want %d", i, got, tc.shared)
				}
			}
			b.mu.Lock()
			used := b.checkpointBytes - reserved
			b.mu.Unlock()
			if used > min(5, tc.limit)*size {
				t.Errorf("retained %d snapshots above limit", used/size)
			}
		})
	}
}

func TestMetalBranchReusesIdlePage(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = metalKVPageTokens + 8
	raw := batchPrefixFixture(t, "qwen35", 96)
	for _, q8 := range []bool{false, true} {
		t.Run(fmt.Sprintf("q8=%t", q8), func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(4 * metalKVPageTokens)}
			if q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 96, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			p := b.paged
			ids := make([]int, end+1)
			input := make([]int32, end)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			leader := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			defer leader.Release()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input}); err != nil {
				t.Fatal(err)
			}
			// Fill the remaining two pages with an unrelated idle prefix.
			other := b.NewSequence().(*metalBatchSequence)
			for range 2 {
				p.appendPage(other.slot, b.takePagedPage())
			}
			p.publishPrefix(other, make([]int, 2*metalKVPageTokens))
			other.Release()
			if len(p.free) != 0 || p.idle.Len() != 2 {
				t.Fatal("expected a full pool with two idle pages")
			}
			leader.rememberBlockPrefix(ids[:end], branchCheckpoint)
			want := readPagedLogits(t, b, leader, 11)
			if p.states.Len() != 1 || len(p.free) != 0 {
				t.Fatal("failed to save a partial branch in an idle page")
			}
			next := b.NewSequenceForPrompt(ids)
			defer next.Release()
			if next.Len() != end || !slices.Equal(readPagedLogits(t, b, next, 11), want) {
				t.Fatal("idle page restore changed the continuation")
			}
			if p.states.Len() != 1 || p.idle.Len() != 1 || len(p.free) != 0 {
				t.Fatal("expected only the branch to remain idle")
			}
			if _, ok := b.copyBranchPage(p.idle.Front().Value.(*metalCachedPage).page); ok || p.states.Len() != 1 {
				t.Fatal("recycled the saved branch itself")
			}
		})
	}
}

func TestMetalSlotSimilarityPreservesSharedPages(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const size = 128
	raw := batchPrefixFixture(t, "llama", size)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, size, WithMetalKVPoolTokens(256), WithMetalSlotPromptSimilarity(0))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	prompt := make([]int, metalKVPageTokens+1)
	tokens := make([]int32, metalKVPageTokens)
	for i := range tokens {
		prompt[i] = i + 1
		tokens[i] = int32(prompt[i])
	}
	source := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	if _, err := b.Prefill([]gpudecode.BatchSequence{source}, [][]int32{tokens}); err != nil {
		t.Fatal(err)
	}
	source.RememberConsumed(prompt[:metalKVPageTokens])
	page := b.paged.pages[source.slot][0]
	source.Release()
	next := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	defer next.Release()
	if next.slot == source.slot || next.Len() != metalKVPageTokens || b.paged.pages[next.slot][0] != page {
		t.Fatalf("slot %d reused %d tokens from slot %d", next.slot, next.Len(), source.slot)
	}
}

func TestMetalParkEvictedCheckpoint(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = 2 * metalKVPageTokens
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, tc := range []struct {
		name string
		want int
	}{
		{"empty", end}, {"older Q8", end}, {"newer", 0}, {"busy", 0}, {"copy failure", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(256), WithMetalSlotPromptSimilarity(.1)}
			if tc.name == "older Q8" {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, end+1)
			input := make([]int32, end)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			ids[end] = 11
			leader := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			if tc.name == "older Q8" {
				// A boundary parked during prefill must age before the
				// completed history, even though its slot was taken later.
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input[:metalKVPageTokens]}); err != nil {
					t.Fatal(err)
				}
				leader.parkPromptCheckpoint(ids[:metalKVPageTokens])
				if b.prefixes[1].parked.length != metalKVPageTokens {
					t.Fatal("missing intermediate checkpoint")
				}
			}
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input[leader.Len():]}); err != nil {
				t.Fatal(err)
			}
			leader.RememberPrompt(ids[:end])
			want := readPagedLogits(t, b, leader, 11)
			leader.RememberConsumed(ids)
			leader.Release()
			var busy gpudecode.BatchSequence
			old := metalPrefixDigest{length: metalKVPageTokens, key: metalKVHash{1}}
			switch tc.name {
			case "copy failure":
				b.prefixes[1].parked = old
			case "newer":
				b.prefixes[1] = metalSlotPrefix{parked: old, used: b.prefixEpoch + 1}
			case "busy":
				busy = b.NewSequenceForPrompt([]int{71, 72})
				defer busy.Release()
			}
			refs := slices.Clone(b.paged.refs)
			newRecorder := b.model.ops.newRecorder
			if tc.name == "copy failure" {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("no recorder") }
			}
			// Force the page checkpoint buffer to be reused. Release it before
			// restoring to prove the saved state is independent of that buffer.
			bytes := b.checkpointBytes
			b.checkpointBytes = metalPrefixCheckpointBytes
			state := b.allocatePrefixState()
			b.model.ops.newRecorder = newRecorder
			if state.b == nil || state.n*4 != bytes || b.paged.states.Len() != 0 || !slices.Equal(refs, b.paged.refs) {
				t.Fatal("checkpoint transfer changed page references or allocated storage")
			}
			b.checkpointBytes = bytes
			b.releasePrefixState(state)
			if tc.name == "newer" && b.prefixes[1].parked != old {
				t.Fatal("overwrote a newer checkpoint")
			}
			if tc.name == "copy failure" && b.prefixes[1].parked.length != 0 {
				t.Fatal("failed transfer retained a stale digest")
			}
			if busy != nil && b.slots[1] != busy {
				t.Fatal("overwrote a busy slot")
			}
			next := b.NewSequenceForPrompt(ids)
			defer next.Release()
			if next.Len() != tc.want {
				t.Fatalf("restored %d rows, want %d", next.Len(), tc.want)
			}
			if tc.want != 0 && !slices.Equal(readPagedLogits(t, b, next, 11), want) {
				t.Fatal("transferred state changed logits")
			}
		})
	}
}

func TestMetalEvictedPrivatePrompt(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = 2*metalKVPageTokens - 1
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, tc := range []struct {
		name     string
		pages    int
		q8, fail bool
	}{
		{"f16", 4, false, false}, {"q8", 4, true, false}, {"full pool", 2, false, false}, {"copy failure", 4, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(tc.pages * metalKVPageTokens), WithMetalSlotPromptSimilarity(.1)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, end+1)
			input := make([]int32, end)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			ids[end] = 11
			owner := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{owner}, [][]int32{input}); err != nil {
				t.Fatal(err)
			}
			owner.RememberPrompt(ids[:end])
			want := readPagedLogits(t, b, owner, 11)
			owner.RememberConsumed(ids)
			owner.Release()
			free := len(b.paged.free)
			start := b.model.ops.newRecorder
			if tc.fail {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("no recorder") }
			}
			// Force recycling of the private snapshot, then release its buffer.
			bytes := b.checkpointBytes
			b.checkpointBytes = metalPrefixCheckpointBytes
			state := b.allocatePrefixState()
			b.model.ops.newRecorder = start
			if state.b == nil || state.n*4 != bytes {
				t.Fatal("did not recycle the private state")
			}
			b.checkpointBytes = bytes
			b.releasePrefixState(state)
			if !slices.Equal(b.prefixes[owner.slot].live, ids) {
				t.Fatal("owner lost its continuation")
			}
			if tc.fail || free == 0 {
				if len(b.paged.free) != free || len(b.paged.pages[1]) != 0 || len(b.prefixes[1].live) != 0 {
					t.Fatal("failed transfer claimed an idle slot or page")
				}
				return
			}
			if len(b.paged.free) != free-1 || b.paged.pages[0][0] != b.paged.pages[1][0] || b.paged.pages[0][1] == b.paged.pages[1][1] {
				t.Fatal("expected one shared full page and independent tails")
			}
			if !b.prefixes[1].idleReplay {
				t.Fatal("eviction lost the replay marker")
			}
			repeat := b.NewSequenceForPrompt(ids)
			if repeat.(*metalBatchSequence).livePrefix {
				t.Fatal("restoring an evicted replay would save it again")
			}
			defer repeat.Release()
			if repeat.Len() != end || !slices.Equal(readPagedLogits(t, b, repeat, 11), want) {
				t.Fatal("replaying the partial page changed logits")
			}
			continued := b.NewSequenceForPrompt(append(ids, 12))
			defer continued.Release()
			if continued.Len() != len(ids) {
				t.Fatalf("continuation reused %d, want %d", continued.Len(), len(ids))
			}
		})
	}
}

func TestMetalReplayUnderSnapshotPressure(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const page = metalKVPageTokens
	raw := batchPrefixFixture(t, "qwen35", 192)
	for _, tc := range []struct {
		name       string
		end, other int
	}{
		{"aligned", 3 * page, 3 * page}, {"partial", 3*page + 1, 3 * page}, {"longer prefill", 3 * page, 4 * page},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 192, WithMetalKVPoolTokens(384), WithMetalSlotPromptSimilarity(.1))
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			// Model a working set with three snapshot buffers and no spare slot.
			reserved := metalPrefixCheckpointBytes - 3*b.model.qwen35StateFloats()*4
			b.checkpointBytes = reserved
			defer func() { b.checkpointBytes -= reserved }()
			start := func(n, seed int) (*metalBatchSequence, []int) {
				ids := make([]int, n+1)
				for i := range ids {
					ids[i] = seed + i%19
				}
				return b.NewSequenceForPrompt(ids).(*metalBatchSequence), ids
			}
			prefill := func(seq *metalBatchSequence, ids []int) {
				t.Helper()
				var input []int32
				for _, id := range ids[seq.Len():] {
					input = append(input, int32(id))
				}
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{input}); err != nil {
					t.Fatal(err)
				}
			}
			a, ids := start(tc.end, 1)
			prefill(a, ids[:tc.end])
			a.RememberPrompt(ids[:tc.end])
			want := readPagedLogits(t, b, a, int32(ids[tc.end]))
			a.RememberConsumed(ids)
			a.Release()
			other, tokens := start(tc.other, 31)
			defer other.Release()
			prefill(other, tokens[:page])
			other.rememberBlockPrefix(tokens[:page], periodicCheckpoint)
			periodic := b.paged.byHash[other.cachedHash]
			prefill(other, tokens[:2*page])
			other.rememberBlockPrefix(tokens[:2*page], branchCheckpoint)
			branch := b.paged.byHash[other.cachedHash]
			prefill(other, tokens[:tc.other])
			other.RememberPrompt(tokens[:tc.other])
			if b.checkpointBytes != metalPrefixCheckpointBytes || branch.state.b == nil {
				t.Fatal("lost branch checkpoint or changed the snapshot budget")
			}
			next := b.NewSequenceForPrompt(ids)
			defer next.Release()
			if tc.other > tc.end {
				if periodic.state.b == nil || next.Len() != 0 {
					t.Fatal("short history displaced longer prefill coverage")
				}
				return
			}
			if periodic.state.b != nil || next.Len() != tc.end {
				t.Fatalf("restored %d rows, want %d", next.Len(), tc.end)
			}
			if !slices.Equal(readPagedLogits(t, b, next, int32(ids[tc.end])), want) {
				t.Fatal("replaying retained state changed logits")
			}
		})
	}
}

func TestMetalSlotOnlyCache(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const size = 128
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			raw := batchPrefixFixture(t, arch, size)
			if dec, err := NewBatchedMetalFromGGUF(raw, 2, size, WithMetalKVPoolTokens(2*size), WithMetalSlotOnlyCache(), WithMetalKVDiskCache(t.TempDir(), -1, 32)); err == nil {
				dec.Close()
				t.Fatal("accepted disk persistence with slot-only caching")
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, size, WithMetalKVPoolTokens(2*size), WithMetalSlotOnlyCache())
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			prompt := make([]int, 66)
			input := make([]int32, 65)
			for i := range input {
				prompt[i] = 1 + i%19
				input[i] = int32(prompt[i])
			}
			first := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{first}, [][]int32{input}); err != nil {
				t.Fatal(err)
			}
			first.RememberPrompt(prompt[:65])
			first.RememberConsumed(prompt[:65])
			first.Release()
			if len(b.paged.byHash) != 0 || b.checkpointBytes != 0 {
				t.Fatal("allocated a separate prompt cache")
			}
			next := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
			if next.Len() != 65 {
				t.Fatalf("reused %d tokens, want 65", next.Len())
			}
			next.Release()
			if len(b.paged.free) != len(b.paged.refs) || b.paged.idle.Len() != 0 {
				t.Fatal("retained detached pages")
			}
		})
	}
}

func TestMetalLivePrefixBranch(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const size = 640
	raw := batchPrefixFixture(t, "qwen35", size)
	for _, tc := range []struct {
		name                string
		length, limit, want int
		slotOnly            bool
	}{
		{"aligned", 512, 0, 512, false},
		{"partial", 511, 0, 511, false},
		{"minimum", 256, 2, 256, false},
		{"short", 255, 0, 255, false},
		{"page", 32, 2, 32, false},
		{"sub-page", 31, 0, 0, false},
		{"short-limited", 128, 1, 0, false},
		{"disabled", 512, -1, 0, false},
		{"byte-limit", 512, 0, 0, false},
		{"prompt-only", 512, 1, 0, false},
		{"slot-only", 512, 0, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(size)}
			if tc.slotOnly {
				opts = append(opts, WithMetalSlotOnlyCache())
			}
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, size, opts...)
			if err != nil {
				t.Fatal(err)
			}
			cfg := BatchSchedulerConfig{ReusePrompt: true, MaxCheckpoints: tc.limit}
			if tc.name == "byte-limit" {
				cfg.PromptCacheBytes = dec.(*batchedMetalDecoder).snapshotBytes()
				cfg.CacheIdleSlots = new(bool)
			}
			scheduler, err := NewBatchScheduler(dec, cfg)
			if err != nil {
				dec.Close()
				t.Fatal(err)
			}
			defer scheduler.Close()
			checkLivePrefixBranch(t, scheduler, tc.length, tc.want)
		})
	}
}

func TestRoutedMLXLivePrefixBranch(t *testing.T) {
	b := openMLX4ExpertBatch(t, 1)
	scheduler, err := NewBatchScheduler(b, BatchSchedulerConfig{ReusePrompt: true, Speculative: SpeculativeOff})
	if err != nil {
		t.Fatal(err)
	}
	defer scheduler.Close()
	for _, length := range []int{256, 511, 512, 1024} {
		checkLivePrefixBranch(t, scheduler, length, length)
	}
}

func checkLivePrefixBranch(t *testing.T, scheduler *BatchScheduler, length, hit int) {
	t.Helper()
	run := func(prompt []int, want int) []float64 {
		t.Helper()
		sampler := &prefixProbeSampler{}
		stream, err := scheduler.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(t.Context()); err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(t.Context()); err != io.EOF {
			t.Fatalf("finish: %v", err)
		}
		if got := stream.CachedPromptTokens(); got != want {
			t.Fatalf("prompt length %d reused %d, want %d", len(prompt), got, want)
		}
		return sampler.logits
	}
	seed := make([]int, length)
	for i := range seed {
		seed[i] = 1 + i%29
	}
	seed[0] = 1 + length%37
	run(seed, 0)
	branch := append(slices.Clone(seed), 31, 32, 33)
	want := run(branch, len(seed))
	run(append(slices.Clone(seed), 41, 42, 43), hit)
	if hit != 0 {
		// At 511 tokens the first branch also created a full
		// page checkpoint one token beyond the shared seed.
		reused := hit
		if length == 511 {
			reused = 512
		}
		got := run(branch, reused)
		if len(want) == 0 || !slices.Equal(got, want) {
			t.Fatal("restoring the branch changed continuation scores")
		}
	}
}

func TestMetalDenseBatchReplay(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = 128
	raw := batchPrefixFixture(t, "qwen35", limit)
	for _, tc := range []struct {
		name      string
		capacity  int
		positions [3]int
	}{
		{"fresh", 3, [3]int{}},
		{"pressure", 1, [3]int{}},
		{"mixed", 3, [3]int{0, 31, 64}},
		{"mixed-pressure", 1, [3]int{7, 31, 64}},
		{"aligned", 3, [3]int{31, 28, 57}},
		{"aligned-pressure", 1, [3]int{31, 28, 57}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			capacity := tc.capacity
			dec, err := NewBatchedMetalFromGGUF(raw, 3, limit, WithMetalKVPoolTokens(3*limit))
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			b.checkpointBytes = metalPrefixCheckpointBytes - capacity*int(b.snapshotBytes())
			prompts := [][]int{{1, 2}, {3, 4, 5, 6, 7}, {8, 9, 10, 11, 12, 13, 14, 15}}
			var active []gpudecode.BatchSequence
			var groups [][]int32
			for i, prompt := range prompts {
				pos := tc.positions[i]
				if pos > 0 {
					prompt = append(slices.Repeat([]int{20 + i}, pos), prompt...)
					prompts[i] = prompt
				}
				seq := b.NewSequenceForPrompt(prompt)
				active = append(active, seq)
				group := make([]int32, len(prompt))
				for i, id := range prompt {
					group[i] = int32(id)
				}
				if pos > 0 {
					if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{group[:pos]}); err != nil {
						t.Fatal(err)
					}
				}
				groups = append(groups, group[pos:])
			}
			replay := make([][]int, len(prompts))
			for i, prompt := range prompts {
				replay[i] = prompt[:len(prompt)-1]
			}
			_, scores, err := b.selectedStep(active, groups, 0, false, replay)
			if err != nil {
				t.Fatal(err)
			}
			width := scores.Cols()
			want := make([]float32, width*len(active))
			if err := scores.DownloadF32(want); err != nil {
				t.Fatal(err)
			}
			scores.Free()
			for i, seq := range active {
				seq.(*metalBatchSequence).RememberConsumed(prompts[i])
				seq.Release()
			}
			if b.checkpointBytes != metalPrefixCheckpointBytes {
				t.Fatalf("snapshot bytes %d, want %d", b.checkpointBytes, metalPrefixCheckpointBytes)
			}
			hits := 0
			for i, prompt := range prompts {
				if len(replay[i])%metalKVPageTokens == 0 {
					if _, boundary := b.paged.matchPrefix(replay[i], true, ""); boundary == nil || boundary.state.b == nil {
						continue
					}
				} else if b.prefixes[i].state.b == nil {
					continue
				}
				seq := b.NewSequenceForPrompt(prompt)
				last := len(prompt) - 1
				if seq.Len() != last {
					t.Fatalf("prompt %d restored %d rows, want %d", i, seq.Len(), last)
				}
				got := readPagedLogits(t, b, seq, int32(prompt[last]))
				checkMLX4Distribution(t, got, want[i*width:][:width], last, 1)
				seq.Release()
				hits++
			}
			if hits != capacity {
				t.Fatalf("restored %d, want %d, bytes %d", hits, capacity, b.checkpointBytes)
			}
		})
	}
}

func TestMetalDeferredReplayTail(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const end = 2*metalKVPageTokens - 1
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, tc := range []struct {
		name     string
		q8, fail bool
	}{
		{"f16", false, false}, {"q8", true, false}, {"copy-failure", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(3 * metalKVPageTokens)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 3, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, end+1)
			input := make([]int32, end)
			for i := range input {
				ids[i] = 1 + i%29
				input[i] = int32(ids[i])
			}
			ids[end] = 11
			owner := b.NewSequenceForPrompt(ids)
			holder := b.NewSequence()
			defer owner.Release()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{owner, holder}, [][]int32{input, {5}}); err != nil {
				t.Fatal(err)
			}
			p := b.paged
			if len(p.free) != 0 || !b.copyIdleState(0, 2, end) || !b.publishIdleReplay(0, 2, ids[:end]) {
				t.Fatal("failed to park with no spare page")
			}
			tail := p.pages[0][1]
			if p.pages[2][1] != tail || p.refs[tail] != 2 {
				t.Fatal("idle replay did not share the final page")
			}
			if choice := b.selectPrefixSlot(ids, end, false, "", 0); choice.length != 0 {
				t.Fatal("credited replay without writable storage")
			}
			want := readPagedLogits(t, b, owner, 11)
			holder.Release()
			start := b.model.ops.newRecorder
			if tc.fail {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("no recorder") }
			}
			repeat := b.NewSequenceForPrompt(ids)
			b.model.ops.newRecorder = start
			defer repeat.Release()
			if p.refs[tail] != 1 {
				t.Fatal("source tail still shared")
			}
			if tc.fail {
				if repeat.Len() != 0 || len(p.free) != 1 {
					t.Fatal("failed copy kept a rewound state or leaked a page")
				}
				return
			}
			if repeat.Len() != end || p.pages[2][1] == tail || p.pages[2][0] != p.pages[0][0] {
				t.Fatal("replay did not detach only its tail")
			}
			if !slices.Equal(readPagedLogits(t, b, repeat, 11), want) {
				t.Fatal("deferred copy changed logits")
			}
		})
	}
}

// An extension consumes the idle scan. Its sibling must still be
// able to restore the full pages and the state at their boundary.
func TestMetalIdleReplaySibling(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 192)
	const header = 4 * metalKVPageTokens
	for _, tc := range []struct {
		name                 string
		length, extra, limit int
		q8, fail, save       bool
	}{
		{"one page", metalKVPageTokens, 2, 0, false, false, true},
		{"aligned", header, 2, 0, false, false, true},
		{"q8", header, 2, 0, true, false, true},
		{"exact", header, 1, 0, false, false, false},
		{"partial", header + 1, 2, 0, false, false, true},
		{"last row", header + metalKVPageTokens - 1, 2, 0, true, false, true},
		{"short", metalKVPageTokens - 1, 2, 0, false, false, true},
		{"minimum", 8, 2, 0, true, false, true},
		{"below minimum", 7, 2, 0, false, false, false},
		{"short exact", 15, 1, 0, false, false, false},
		{"short copy failure", 15, 2, 0, false, true, false},
		{"partial exact", header + 1, 1, 0, false, false, false},
		{"partial copy failure", header + 1, 2, 0, false, true, false},
		{"no spare", header + 1, 2, 0, false, false, false},
		{"byte limit", header + 1, 2, 0, false, false, false},
		{"single snapshot", header, 2, 1, false, false, false},
		{"disabled", header, 2, -1, false, false, false},
		{"copy failure", header, 2, 0, false, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			capacity := 3 * 192
			if tc.name == "no spare" {
				capacity = header + 2*metalKVPageTokens
			}
			opts := []MetalBatchOption{WithMetalKVPoolTokens(capacity)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 3, 192, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, tc.length+tc.extra)
			rows := make([]int32, tc.length)
			for i := range rows {
				ids[i] = 1 + i%29
				rows[i] = int32(ids[i])
			}
			ids[tc.length] = 17
			owner := b.NewSequenceForPrompt(ids)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{owner}, [][]int32{rows}); err != nil {
				t.Fatal(err)
			}
			if !b.copyIdleState(0, 1, tc.length) || !b.publishIdleReplay(0, 1, ids[:tc.length]) {
				t.Fatal("failed to park replay")
			}
			want := readPagedLogits(t, b, owner, 11)
			if tc.name == "no spare" {
				defer owner.Release()
			} else {
				owner.Release()
			}
			first := b.NewSequenceForPrompt(ids)
			defer first.Release()
			if first.Len() != tc.length {
				t.Fatalf("restored %d rows", first.Len())
			}
			before := len(b.paged.free)
			if tc.name == "no spare" && before != 0 {
				t.Fatal("expected a full page pool")
			}
			start := b.model.ops.newRecorder
			if tc.fail {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("no recorder") }
			}
			scheduler := BatchScheduler{cfg: BatchSchedulerConfig{MaxCheckpoints: tc.limit}}
			if tc.name == "byte limit" {
				scheduler.cfg.PromptCacheBytes = 2*b.snapshotBytes() + b.paged.layout.pageBytes - 1
			}
			req := &scheduledBatchRequest{history: ids, promptLen: len(ids), reusePrompt: true, stream: new(BatchStream)}
			scheduler.configureSequence(req, first)
			b.model.ops.newRecorder = start
			tail := tc.length % metalKVPageTokens
			if tc.save && tail != 0 {
				before--
			}
			if len(b.paged.free) != before {
				t.Fatalf("free pages %d, want %d", len(b.paged.free), before)
			}
			var wantBytes int64
			if tc.save {
				wantBytes = b.snapshotBytes()
				key := first.(*metalBatchSequence).cachedHash
				if tc.length < metalKVPageTokens {
					key = b.paged.rootHash
				}
				if tail != 0 {
					key = metalPrefixHash(key, ids[tc.length-tail:tc.length])
				}
				entry := b.paged.byHash[key]
				if entry == nil || entry.kind != promptCheckpoint || entry.queued {
					t.Fatal("missing prompt checkpoint or unexpected queue protection")
				}
			}
			if int64(b.checkpointBytes) != wantBytes {
				t.Fatalf("snapshot bytes %d, want %d", b.checkpointBytes, wantBytes)
			}
			readPagedLogits(t, b, first, 17)
			sibling := append(slices.Clone(ids[:tc.length]), 11)
			next := b.NewSequenceForPrompt(sibling)
			defer next.Release()
			if !tc.save {
				if next.Len() != 0 {
					t.Fatalf("unexpected sibling hit %d", next.Len())
				}
				return
			}
			if next.Len() != tc.length || !slices.Equal(readPagedLogits(t, b, next, 11), want) {
				t.Fatalf("sibling did not resume correctly at %d", tc.length)
			}
		})
	}
}

// A private snapshot already holds the correct state. The cache must
// transfer that buffer once, and only after copying the writable page.
func TestMetalPrivateReplaySibling(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, tc := range []struct {
		end  int
		fail bool
	}{
		{8, false}, {8, true}, {31, false}, {31, true}, {63, false}, {63, true},
	} {
		end, fail := tc.end, tc.fail
		t.Run(fmt.Sprintf("rows=%d/fail=%t", end, fail), func(t *testing.T) {
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, WithMetalKVPoolTokens(256))
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, end+2)
			tokens := make([]int32, end)
			for i := range tokens {
				ids[i] = 1 + i%29
				tokens[i] = int32(ids[i])
			}
			ids[end] = 11
			owner := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			// Block the spare-slot continuation path during admission.
			holder := b.NewSequence()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{owner}, [][]int32{tokens}); err != nil {
				t.Fatal(err)
			}
			owner.RememberPrompt(ids[:end])
			state := b.prefixes[owner.slot].state.b
			if state == nil {
				t.Fatal("missing private snapshot")
			}
			want := readPagedLogits(t, b, owner, 11)
			owner.RememberConsumed(ids[:end+1])
			owner.Release()
			ids[end] = 17
			first := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			defer first.Release()
			if first.Len() != end || !first.replayPrefix {
				t.Fatal("private replay not selected")
			}
			holder.Release()
			free := len(b.paged.free)
			start := b.model.ops.newRecorder
			if fail {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("no recorder") }
			}
			first.rememberLivePrefix(ids[:end])
			b.model.ops.newRecorder = start
			slot := &b.prefixes[first.slot]
			if int64(b.checkpointBytes) != b.snapshotBytes() {
				t.Fatal("snapshot accounting changed")
			}
			if fail {
				if slot.state.b != state || !slices.Equal(slot.prompt, ids[:end]) || len(b.paged.free) != free || b.paged.states.Len() != 0 {
					t.Fatal("failed copy consumed private state or storage")
				}
				return
			}
			if slot.state.b != nil || len(slot.prompt) != 0 || b.paged.states.Len() != 1 || len(b.paged.free) != free-1 {
				t.Fatal("incorrect branch ownership")
			}
			entry := b.paged.states.Front().Value.(*metalCachedPage)
			if entry.state.b != state || entry.page == b.paged.pages[first.slot][end/metalKVPageTokens] {
				t.Fatal("expected original snapshot and distinct tail")
			}
			readPagedLogits(t, b, first, 17)
			sibling := b.NewSequenceForPrompt(append(slices.Clone(ids[:end]), 11))
			defer sibling.Release()
			if sibling.Len() != end || !slices.Equal(readPagedLogits(t, b, sibling, 11), want) {
				t.Fatal("sibling logits changed")
			}
		})
	}
}

// Two equal-length prompts that differ only at the last row need
// independent tail pages and recurrent states after either writer advances.
func TestMetalRootReplayLogits(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	dec, err := NewBatchedMetalFromGGUF(raw, 3, 128, WithMetalKVPoolTokens(384))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	const n = 31
	ids := make([]int, n+1)
	ids[n] = 11
	var want [2][]float32
	for i := range want {
		ids[n-1] = i + 1
		seq := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
		if seq.Len() != 0 {
			t.Fatal("unrelated tail matched")
		}
		rows := make([]int32, n)
		rows[n-1] = int32(i + 1)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{rows}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(ids[:n])
		want[i] = readPagedLogits(t, b, seq, 11)
		seq.RememberConsumed(ids)
		seq.Release()
		extension := append(slices.Clone(ids[:n]), 17, 13)
		first := b.NewSequenceForPrompt(extension).(*metalBatchSequence)
		if first.slot == seq.slot || first.Len() != n || !first.replayPrefix {
			t.Fatal("missing spare-slot replay")
		}
		first.rememberLivePrefix(extension[:n])
		readPagedLogits(t, b, first, 17)
		first.Release()
		// Remove the original private prompt so only the root can hit.
		b.dropSlotPrefix(seq.slot)
		b.paged.trim(seq.slot, 0)
	}
	if slices.Equal(want[0], want[1]) {
		t.Fatal("fixture did not distinguish tails")
	}
	for i := range 6 {
		ids[n-1] = 1 + i%2
		seq := b.NewSequenceForPrompt(ids)
		if seq.Len() != n || !slices.Equal(readPagedLogits(t, b, seq, 11), want[i%2]) {
			t.Fatalf("replay %d restored incorrect state", i)
		}
		seq.Release()
	}
}

func TestMetalParkedRootReplay(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35", 128)
	for _, q8 := range []bool{false, true} {
		t.Run(fmt.Sprintf("q8=%t", q8), func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(1024), WithMetalSlotPromptSimilarity(.1)}
			if q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 8, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			p := b.paged
			const n = metalKVPageTokens - 1
			ids := make([]int, n+1)
			ids[n] = 11
			save := func(id int) []float32 {
				t.Helper()
				ids[n-1] = id
				seq := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
				defer seq.Release()
				if seq.Len() != 0 {
					t.Fatal("different final row matched")
				}
				rows := make([]int32, n)
				rows[n-1] = int32(id)
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{rows}); err != nil {
					t.Fatal(err)
				}
				seq.replayPrefix = true
				seq.rememberLivePrefix(ids[:n])
				return readPagedLogits(t, b, seq, 11)
			}
			for _, id := range []int{1, 2} {
				save(id)
			}
			want := save(3)
			save(4)
			check := func(id int, want []float32) {
				t.Helper()
				ids[n-1] = id
				seq := b.NewSequenceForPrompt(ids)
				defer seq.Release()
				if want == nil {
					if seq.Len() != 0 {
						t.Fatalf("expected miss, got %d", seq.Len())
					}
					return
				}
				if seq.Len() != n || !slices.Equal(readPagedLogits(t, b, seq, 11), want) {
					t.Fatalf("bad restore for %d at %d", id, seq.Len())
				}
			}
			check(3, want)
			save(5)
			check(4, nil)
			check(3, want)
			if p.states.Len() != 2 || int64(b.checkpointBytes) != 2*b.snapshotBytes() {
				t.Fatal("overflow allocated another checkpoint")
			}
			key := metalPrefixHash(p.rootHash, ids[:n])
			entry := p.byHash[key]
			if entry == nil || entry.idle == nil || p.refs[entry.page] != 0 {
				t.Fatal("parked tail is pinned")
			}
			p.free = append(p.free, b.evictIdlePage(entry.idle))
			check(3, nil)
		})
	}
}
