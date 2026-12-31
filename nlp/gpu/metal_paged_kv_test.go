//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func TestMetalPagedKVMatchesContiguous(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const ctxSize = 4160
	lengths := []int{1, 31, 32, 33, 4095, 4096, 4097}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	open := func(options ...MetalBatchOption) *batchedMetalDecoder {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, len(lengths), ctxSize, options...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(dec.Close)
		return dec.(*batchedMetalDecoder)
	}
	contiguous := open()
	const budget = 397 * 32 * 64 * 4 * 2
	paged := open(WithMetalKVPoolBytes(budget))
	a, b := make([]gpudecode.BatchSequence, len(lengths)), make([]gpudecode.BatchSequence, len(lengths))
	prompts := make([][]int32, len(lengths))
	for i, length := range lengths {
		a[i], b[i] = contiguous.NewSequence(), paged.NewSequence()
		prompts[i] = make([]int32, length)
		for j := range prompts[i] {
			prompts[i][j] = int32(7 + (j*13+i*19)%39)
		}
	}
	logits := func(dec *batchedMetalDecoder, seqs []gpudecode.BatchSequence, ids []int32) []float32 {
		t.Helper()
		value, err := dec.Logits(seqs, ids)
		if err != nil {
			t.Fatal(err)
		}
		defer value.Free()
		out := make([]float32, value.Rows()*value.Cols())
		if err := value.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	wantIDs, err := contiguous.Prefill(a, prompts)
	if err != nil {
		t.Fatal(err)
	}
	gotIDs, err := paged.Prefill(b, prompts)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(gotIDs, wantIDs) {
		t.Fatalf("paged prefill predicted %v, want %v", gotIDs, wantIDs)
	}
	got, want := logits(paged, b, gotIDs), logits(contiguous, a, wantIDs)
	if !slices.Equal(got, want) {
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("logit row %d index %d: paged %g, contiguous %g", i/128, i%128, got[i], want[i])
			}
		}
	}

	// Fork sealed pages without allocating or copying their key/value data.
	b[0].Release()
	fork := paged.NewSequence()
	source := b[len(b)-1]
	if err := paged.forkPromptPrefixes([]promptPrefixFork{{source: source, target: fork, length: 64}}); err != nil {
		t.Fatal(err)
	}
	sourcePages := paged.paged.pages[source.(*metalBatchSequence).slot][:2]
	forkSlot := fork.(*metalBatchSequence).slot
	if !slices.Equal(sourcePages, paged.paged.pages[forkSlot]) ||
		paged.paged.refs[sourcePages[0]] != 2 || paged.paged.refs[sourcePages[1]] != 2 {
		t.Fatal("fork did not retain the same physical pages")
	}
	a[0].Release()
	ref := contiguous.NewSequence()
	if err := contiguous.forkPromptPrefixes([]promptPrefixFork{{source: a[len(a)-1], target: ref, length: 64}}); err != nil {
		t.Fatal(err)
	}
	forkLogits := logits(paged, []gpudecode.BatchSequence{fork}, []int32{29})
	refLogits := logits(contiguous, []gpudecode.BatchSequence{ref}, []int32{29})
	if !slices.Equal(forkLogits, refLogits) {
		t.Fatal("forked attention diverged from cold prefill")
	}

	// Replace one logical page with a known different, valid physical page.
	p := paged.paged
	old := p.tableHost[forkSlot*p.stride]
	otherSlot := b[2].(*metalBatchSequence).slot
	p.tableHost[forkSlot*p.stride] = math.Float32frombits(p.layout.shaderPage(p.pages[otherSlot][0]))
	p.dirty = true
	mutated := logits(paged, []gpudecode.BatchSequence{fork}, []int32{19})
	p.tableHost[forkSlot*p.stride] = old
	p.dirty = true
	unmutated := logits(contiguous, []gpudecode.BatchSequence{ref}, []int32{19})
	if slices.Equal(mutated, unmutated) {
		t.Fatal("wrong physical page did not change logits")
	}
}

func TestMetalPagedLlama3BDeclaredContext(t *testing.T) {
	path := os.Getenv("GOAI_TEST_PAGED_LLAMA_GGUF")
	if path == "" || !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("set GOAI_TEST_PAGED_LLAMA_GGUF to Llama 3.2 3B and use Metal tier 2")
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const slots, contextSize = 64, 8192
	dec, err := NewBatchedMetalFromGGUF(raw, slots, contextSize, WithMetalKVPoolBytes(2<<30))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	if b.Ctx() != contextSize {
		t.Fatalf("context = %d, want %d", b.Ctx(), contextSize)
	}
	// A short request needs only its active pages, independent of declared context.
	active := make([]gpudecode.BatchSequence, slots)
	prompts := make([][]int32, slots)
	for i := range active {
		active[i] = b.NewSequence()
		if active[i] == nil {
			t.Fatalf("could not reserve slot %d", i)
		}
		prompts[i] = make([]int32, 31+i%3)
		for j := range prompts[i] {
			prompts[i][j] = int32(17 + (i*19+j*11)%83)
		}
	}
	next, err := b.Prefill(active, prompts)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.Decode(active, next); err != nil {
		t.Fatal(err)
	}
	p := b.paged
	var live int
	for _, slot := range p.pages {
		live += len(slot)
	}
	expected := p.layout.seed
	if live > expected {
		extents := (live-expected-1)/p.layout.extent + 1
		expected = min(p.layout.pages, expected+extents*p.layout.extent)
	}
	if live > 2*slots || len(p.refs) != expected {
		t.Fatalf("allocated %d pages, want %d with %d live for %d short slots",
			len(p.refs), expected, live, slots)
	}
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		t.Fatal(err)
	}
	bytes := int64(len(p.refs) * metalKVPageTokens * b.model.kvDim * 4 * len(b.model.blocks))
	t.Logf("%d slots x %d declared context, live=%d allocated=%d KV bytes=%d peak RSS bytes=%d",
		slots, contextSize, live, len(p.refs), bytes, usage.Maxrss)
	if usage.Maxrss >= 32<<30 {
		t.Fatalf("peak RSS exceeded 32 GiB: %d bytes", usage.Maxrss)
	}
}

func TestMetalPagedQwenMatchesContiguous(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	t.Run("compact", func(t *testing.T) { testMetalPagedQwenMatchesContiguous(t, 16) })
	t.Run("tiled", func(t *testing.T) { testMetalPagedQwenMatchesContiguous(t, 515) })
}

func testMetalPagedQwenMatchesContiguous(t *testing.T, chunk int) {
	const ctxSize = 1152
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	open := func(options ...MetalBatchOption) *batchedMetalDecoder {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, options...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(dec.Close)
		return dec.(*batchedMetalDecoder)
	}
	dense, paged := open(), open(WithMetalKVPoolBytes(32<<20))
	a, b := make([]gpudecode.BatchSequence, 2), make([]gpudecode.BatchSequence, 2)
	prompts := [][]int32{make([]int32, 515), make([]int32, 65)}
	for i, prompt := range prompts {
		a[i], b[i] = dense.NewSequence(), paged.NewSequence()
		for j := range prompt {
			prompt[j] = int32(7 + (j*5+i*11)%29)
		}
	}
	prefill := func(d *batchedMetalDecoder, active []gpudecode.BatchSequence) {
		t.Helper()
		for pos := 0; pos < len(prompts[0]); pos += chunk {
			var live []gpudecode.BatchSequence
			var chunks [][]int32
			for i, prompt := range prompts {
				if pos < len(prompt) {
					live = append(live, active[i])
					chunks = append(chunks, prompt[pos:min(pos+chunk, len(prompt))])
				}
			}
			if _, err := d.Prefill(live, chunks); err != nil {
				t.Fatal(err)
			}
		}
	}
	prefill(dense, a)
	prefill(paged, b)
	check := func(a, b []gpudecode.BatchSequence, ids []int32) {
		t.Helper()
		denseLogits, err := dense.Logits(a, ids)
		if err != nil {
			t.Fatal(err)
		}
		defer denseLogits.Free()
		pagedLogits, err := paged.Logits(b, ids)
		if err != nil {
			t.Fatal(err)
		}
		defer pagedLogits.Free()
		want, got := make([]float32, denseLogits.Rows()*denseLogits.Cols()), make([]float32, pagedLogits.Rows()*pagedLogits.Cols())
		if err := denseLogits.DownloadF32(want); err != nil {
			t.Fatal(err)
		}
		if err := pagedLogits.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for i, v := range want {
			if !(math.Abs(float64(got[i]-v)) <= 0.008*max(1, math.Abs(float64(v)))) {
				t.Fatalf("Qwen paged logit %d = %g, dense %g", i, got[i], v)
			}
		}
	}
	check(a, b, []int32{18, 19})
}

func TestMetalPagedSchedulerQueuesPromptsUnderPoolPressure(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const ctxSize = 128
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	const budget = 3 * metalKVPageTokens * 64 * 2 * 4
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, ctxSize, WithMetalKVPoolBytes(budget))
	if err != nil {
		t.Fatal(err)
	}
	gate := make(chan struct{})
	var release sync.Once
	probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder), admit: gate}
	pool := probe.paged
	scheduler, err := NewBatchScheduler(probe, BatchSchedulerConfig{})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer scheduler.Close()
	defer release.Do(func() { close(gate) })
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	var streams [2]*BatchStream
	for i := range streams {
		prompt := make([]int, 33)
		for j := range prompt {
			prompt[j] = 9 + (i*19+j*7)%29
		}
		streams[i], err = scheduler.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 3})
		if err != nil {
			t.Fatal(err)
		}
	}
	release.Do(func() { close(gate) })
	for i, stream := range streams {
		for range 3 {
			if _, err := stream.Next(ctx); err != nil {
				t.Fatalf("slot %d did not finish under pressure: %v", i, err)
			}
		}
		if _, err := stream.Next(ctx); err != io.EOF {
			t.Fatalf("slot %d closed with %v", i, err)
		}
	}
	scheduler.Close()
	if len(pool.refs) != 3 || scheduler.Metrics().PrefillTokens != 64 {
		t.Fatalf("allocated %d pages and evaluated %d prefix tokens, want three pages and no replay",
			len(pool.refs), scheduler.Metrics().PrefillTokens)
	}
}

func readPagedLogits(t *testing.T, b *batchedMetalDecoder, seq gpudecode.BatchSequence, token int32) []float32 {
	t.Helper()
	logits, err := b.Logits([]gpudecode.BatchSequence{seq}, []int32{token})
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	data := make([]float32, logits.Cols())
	if err := logits.DownloadF32(data); err != nil {
		t.Fatal(err)
	}
	return data
}

func TestMetalPagedPrefixRestoresAcrossLiveSlots(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			prefixLen := 64
			if arch == "qwen35" {
				prefixLen = qwenPromptCheckpointTokens
			}
			ctxSize := prefixLen + 64
			raw := batchPrefixFixture(t, arch, ctxSize)
			decoder, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, WithMetalKVPoolBytes(32<<20))
			if err != nil {
				t.Fatal(err)
			}
			defer decoder.Close()
			b := decoder.(*batchedMetalDecoder)
			input := make([]int, prefixLen+1)
			prefix := make([]int32, prefixLen)
			for i := range prefix {
				input[i] = 5 + i*11%31
				prefix[i] = int32(input[i])
			}
			input[prefixLen] = 23
			source := b.NewSequenceForPrompt(input).(*metalBatchSequence)
			cold := b.NewSequence()
			for _, seq := range []gpudecode.BatchSequence{source, cold} {
				if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{prefix}); err != nil {
					t.Fatal(err)
				}
			}
			if arch == "qwen35" {
				source.rememberBlockPrefix(input[:prefixLen], branchCheckpoint)
			} else {
				source.RememberPrompt(input[:prefixLen])
			}
			pages := slices.Clone(b.paged.pages[source.slot])
			restore := func() *metalBatchSequence {
				t.Helper()
				seq := b.NewSequenceForPrompt(input).(*metalBatchSequence)
				if seq.slot == source.slot || seq.Len() != prefixLen || !slices.Equal(b.paged.pages[seq.slot], pages) {
					t.Fatal("new request did not attach the cached physical pages")
				}
				return seq
			}
			want := readPagedLogits(t, b, cold, 23)
			warm := restore()
			if !slices.Equal(readPagedLogits(t, b, warm, 23), want) {
				t.Fatal("hash-restored logits differ from the cold run with matching chunk geometry")
			}
			warm.Release()
			source.Release()
			cold.Release()
			for _, page := range pages {
				if b.paged.refs[page] != 0 {
					t.Fatalf("cached page %d still has a live reference", page)
				}
			}
			b.NewSequence()
			b.NewSequence()
			warm = restore()
			if !slices.Equal(readPagedLogits(t, b, warm, 23), want) {
				t.Fatal("restoring unreferenced pages changed logits")
			}
			warm.Release()
			if arch == "qwen35" {
				entry := b.paged.byHash[source.cachedHash]
				if entry == nil || entry.state.b == nil {
					t.Fatal("the recurrent state was not indexed at the prompt boundary")
				}
				data := make([]float32, entry.state.n)
				if err := entry.state.b.DownloadF32(data); err != nil {
					t.Fatal(err)
				}
				state, window := b.model.qwen35.checkpointSizes()
				for i := state; i < state+window; i++ {
					data[i] = 0.5
				}
				if err := entry.state.b.UploadF32(data); err != nil {
					t.Fatal(err)
				}
				warm = restore()
			} else {
				warm = restore()
				start := warm.slot * b.paged.stride
				b.paged.tableHost[start] = b.paged.tableHost[start+1]
				b.paged.dirty = true
			}
			if slices.Equal(readPagedLogits(t, b, warm, 23), want) {
				t.Fatal("an incorrect prefix component did not change logits")
			}
		})
	}
}

func TestMetalPagedPrefixSurvivesOnePageEviction(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			const prefix = 2 * metalKVPageTokens
			const capacity = prefix + metalKVPageTokens
			raw := batchPrefixFixture(t, arch, capacity)
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, capacity, WithMetalKVPoolTokens(capacity))
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			tokens := make([]int, capacity)
			input := make([]int32, capacity)
			for i := range tokens {
				tokens[i] = 1 + i%29
				input[i] = int32(tokens[i])
			}
			appendTokens := func(seq gpudecode.BatchSequence, prompt []int32) {
				t.Helper()
				if err := cacheBatchPrompts(b, []gpudecode.BatchSequence{seq}, [][]int32{prompt}); err != nil {
					t.Fatal(err)
				}
			}
			source := b.NewSequenceForPrompt(tokens).(*metalBatchSequence)
			appendTokens(source, input[:prefix])
			source.RememberPrompt(tokens[:prefix])
			want := readPagedLogits(t, b, source, input[prefix])
			appendTokens(source, input[prefix+1:])
			source.RememberConsumed(tokens)
			source.Release()

			// Force one page out of a full pool using an uncached request.
			other := b.NewSequence()
			appendTokens(other, make([]int32, metalKVPageTokens))
			other.Release()
			warm := b.NewSequenceForPrompt(tokens[:prefix+1])
			defer warm.Release()
			if warm.Len() != prefix {
				t.Fatalf("reused %d tokens, want %d", warm.Len(), prefix)
			}
			if !slices.Equal(readPagedLogits(t, b, warm, input[prefix]), want) {
				t.Fatal("eviction changed restored logits")
			}
		})
	}
}

func TestMetalPagedQwen9BExtentAllocation(t *testing.T) {
	path := os.Getenv("GOAI_TEST_PAGED_QWEN_GGUF")
	if path == "" || !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("set GOAI_TEST_PAGED_QWEN_GGUF to Qwen3.5-9B Q4_K_M and use Metal tier 2")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 16384, WithMetalKVPoolTokens(16384))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	model := dec.(*batchedMetalDecoder)
	layout := model.paged.layout
	if layout.seed != 64 || layout.extent != 256 {
		t.Fatalf("unexpected 9B checkpoint KV layout: %+v", layout)
	}
	_, before, _, ok := metal.MemoryBudget()
	if !ok {
		t.Fatal("Metal allocation counters unavailable")
	}
	seq := dec.NewSequence()
	if seq == nil {
		t.Fatal("could not reserve a KV slot")
	}
	defer seq.Release()
	if err := model.AdvanceUncomputed(seq, layout.seed*metalKVPageTokens+1); err != nil {
		t.Fatal(err)
	}
	_, after, _, ok := metal.MemoryBudget()
	if !ok || after-before != metalKVExtentBytes || len(model.paged.refs) != layout.seed+layout.extent {
		t.Fatalf("first growth committed %d Metal bytes and %d total pages, want %d bytes and %d pages",
			after-before, len(model.paged.refs), metalKVExtentBytes, layout.seed+layout.extent)
	}
	t.Logf("%d seed pages, %d pages after growth, exact %d additional Metal bytes",
		layout.seed, len(model.paged.refs), after-before)
}

// Compare a cache-only append with a predicting prefill. The next token
// consumes every layer's KV, including the final layer's rotated keys.
func TestMetalDenseCacheOnlyPrefill(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := mappedLlamaFixture(t)
	for _, paged := range []bool{false, true} {
		var options []MetalBatchOption
		if paged {
			options = append(options, WithMetalKVPoolTokens(2*96))
		}
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 96, options...)
		if err != nil {
			t.Fatal(err)
		}
		b := dec.(*batchedMetalDecoder)
		t.Cleanup(b.Close)
		b.model.rotaryGain = 1.125
		for _, length := range []int{1, 17, 65} {
			run := func(cacheOnly bool) []float32 {
				t.Helper()
				seqs := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence()}
				for _, seq := range seqs {
					defer seq.Release()
				}
				prompts := [][]int32{make([]int32, length), make([]int32, max(1, length-3))}
				for i, prompt := range prompts {
					for j := range prompt {
						prompt[j] = int32(1 + (j*17+i*23)%100)
					}
				}
				if cacheOnly {
					if err := b.prefillBatchCache(seqs, prompts); err != nil {
						t.Fatal(err)
					}
				} else if _, err := b.Prefill(seqs, prompts); err != nil {
					t.Fatal(err)
				}
				for i, seq := range seqs {
					if seq.Len() != len(prompts[i]) {
						t.Fatalf("slot %d: advanced to %d", i, seq.Len())
					}
				}
				logits, err := b.Logits(seqs, []int32{23, 47})
				if err != nil {
					t.Fatal(err)
				}
				defer logits.Free()
				out := make([]float32, logits.Rows()*logits.Cols())
				if err := logits.DownloadF32(out); err != nil {
					t.Fatal(err)
				}
				return out
			}
			got := run(true)
			want := run(false)
			if !slices.Equal(got, want) {
				t.Fatalf("paged=%t length=%d: cache-only prefill changed next logits", paged, length)
			}
		}
		if !paged || !metal.RecorderProfilingAvailable() {
			continue
		}
		var profile backend.RecorderProfile
		b.model.ops.newDecodeRecorder = func() (recorder, error) { return b.model.ops.newProfilingRecorder(256, &profile) }
		seq := b.NewSequence()
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{{5, 11, 23}}); err != nil {
			t.Fatal(err)
		}
		seq.Release()
		var appends, attention int
		for _, event := range profile.Events {
			switch event.Label {
			case "mha.paged.f16.rope_append":
				appends++
			case "mha.paged.f16.attention":
				attention++
			}
		}
		if appends != len(b.model.blocks) || attention != appends-1 {
			t.Fatalf("recorded %d KV appends and %d attention passes for %d layers", appends, attention, len(b.model.blocks))
		}
	}
}

func TestMetalPagedDecodeOverlap(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			const limit = 2*metalKVPageTokens + 3
			raw := batchPrefixFixture(t, arch, limit)
			open := func(async bool) *batchedMetalDecoder {
				d, err := NewBatchedMetalFromGGUF(raw, 2, limit, WithMetalKVPoolTokens(4*metalKVPageTokens))
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(d.Close)
				b := d.(*batchedMetalDecoder)
				b.model.ops.asyncEncode = async
				return b
			}
			run := func(async bool) ([]int32, []float32) {
				d := open(async)
				seq := d.NewSequence()
				defer seq.Release()
				peer := d.NewSequence()
				defer peer.Release()
				active := []gpudecode.BatchSequence{seq}
				var ids []int32
				for i := 0; i < limit-2; i++ {
					if i == 3 {
						if err := d.reserveBatchKV([]gpudecode.BatchSequence{peer}, [][]int32{{1}}); err != nil {
							t.Fatal(err)
						}
						if !d.paged.dirty {
							t.Fatal("missing peer page update")
						}
					}
					next, err := d.Decode(active, []int32{int32(1 + i%24)})
					if err != nil {
						t.Fatal(err)
					}
					ids = append(ids, next[0])
					if d.paged.dirty || len(d.paged.pages[0]) != metalKVPages(i+1) {
						t.Fatalf("step %d: unexpected page reservation or pending table upload", i)
					}
					if (d.nextDecode != nil) != async {
						t.Fatalf("step %d: unexpected staged decode", i)
					}
				}
				logits, err := d.Logits(active, []int32{9})
				if err != nil {
					t.Fatal(err)
				}
				defer logits.Free()
				if (d.nextDecode != nil) != async {
					t.Fatal("unexpected staging after logit request")
				}
				values := make([]float32, logits.Cols())
				if err := logits.DownloadF32(values); err != nil {
					t.Fatal(err)
				}
				if _, err := d.Decode(active, []int32{10}); err != nil || d.nextDecode != nil {
					t.Fatalf("context end: %v", err)
				}
				retained := make([]float32, len(values))
				if err := logits.DownloadF32(retained); err != nil || !slices.Equal(values, retained) {
					t.Fatal("decode overwrote caller-owned logits")
				}
				return ids, values
			}
			want, ref := run(false)
			got, values := run(true)
			if !slices.Equal(got, want) || !slices.Equal(values, ref) {
				t.Fatal("paged overlap changed predictions or logits")
			}
		})
	}
}

func TestMetalPagedBatchOverlap(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	for _, arch := range []string{"llama", "qwen35", "qwen35moe"} {
		t.Run(arch, func(t *testing.T) {
			raw := batchPrefixFixture(t, arch, 96)
			run := func(async bool) []float32 {
				d, err := NewBatchedMetalFromGGUF(raw, 2, 96, WithMetalKVPoolTokens(192))
				if err != nil {
					t.Fatal(err)
				}
				defer d.Close()
				b := d.(*batchedMetalDecoder)
				b.model.ops.asyncEncode = async
				loneRecordings := 0
				if arch != "llama" {
					acquire := b.model.ops.newDecodeRecorder
					if acquire == nil {
						t.Fatal("missing single-row Qwen3.5 recorder")
					}
					// Compare the staged path with a serial reference.
					b.model.ops.newDecodeRecorder = nil
					if async {
						b.model.ops.newDecodeRecorder = func() (recorder, error) {
							loneRecordings++
							return acquire()
						}
					}
				}
				seqs := []gpudecode.BatchSequence{d.NewSequence(), d.NewSequence()}
				defer seqs[0].Release()
				defer seqs[1].Release()
				if _, err := d.Decode(seqs[:1], []int32{7}); err != nil {
					t.Fatal(err)
				}
				for i := range metalKVPageTokens + 2 {
					if i == 4 {
						seqs[0], seqs[1] = seqs[1], seqs[0]
					}
					if _, err := d.Decode(seqs, []int32{int32(i % 17), 11}); err != nil {
						t.Fatal(err)
					}
					if (b.nextDecode != nil) != async {
						t.Fatalf("step %d: unexpected staging at lengths %d, %d", i, seqs[0].Len(), seqs[1].Len())
					}
				}
				out, err := d.Logits(seqs, []int32{13, 17})
				if err != nil {
					t.Fatal(err)
				}
				defer out.Free()
				values := make([]float32, 2*out.Cols())
				if err := out.DownloadF32(values); err != nil {
					t.Fatal(err)
				}
				// Only the first single-row call and its staged successor
				// should acquire the concurrent recorder.
				if arch != "llama" && async && loneRecordings != 2 {
					t.Fatalf("got %d single-row recordings, want 2", loneRecordings)
				}
				return values
			}
			if !slices.Equal(run(false), run(true)) {
				t.Fatal("mixed positions changed logits")
			}
		})
	}
}

// A staged attention command binds the slab list, but reads page mappings
// only after submission. Force the next page into a second slab and check
// that the decoder retries a refused reservation without advancing the row.
func TestMetalPagedStagedGrowth(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = (metalKVSeedPages + 1) * metalKVPageTokens
	raw := batchPrefixFixture(t, "llama", limit)
	run := func(grow bool) []float32 {
		d, err := NewBatchedMetalFromGGUF(raw, 2, limit, WithMetalKVPoolTokens(limit))
		if err != nil {
			t.Fatal(err)
		}
		defer d.Close()
		b := d.(*batchedMetalDecoder)
		p := b.paged
		seq := b.NewSequence()
		defer seq.Release()
		if grow {
			peer := b.NewSequence()
			defer peer.Release()
			if err := b.AdvanceUncomputed(peer, (len(p.refs)-1)*metalKVPageTokens); err != nil {
				t.Fatal(err)
			}
		}
		active := []gpudecode.BatchSequence{seq}
		for i := range metalKVPageTokens {
			if _, err := b.Decode(active, []int32{int32(i + 1)}); err != nil {
				t.Fatal(err)
			}
		}
		if b.nextDecode == nil || len(p.pages[0]) != 1 {
			t.Fatal("lookahead must stage without reserving the next page")
		}
		if grow {
			p.growthPaused = func() bool { return true }
			if _, err := b.Decode(active, []int32{7}); !errors.Is(err, errMetalKVGrowthPaused) || seq.Len() != metalKVPageTokens {
				t.Fatalf("growth retry: length %d, error %v", seq.Len(), err)
			}
			p.growthPaused = nil
		}
		if err := b.reserveBatchKV(active, [][]int32{{7}}); err != nil {
			t.Fatal(err)
		}
		if !p.dirty || (b.nextDecode == nil) != grow {
			t.Fatalf("growth %v: wrong mapping or staged command", grow)
		}
		out, err := b.Logits(active, []int32{7})
		if err != nil {
			t.Fatal(err)
		}
		defer out.Free()
		vals := make([]float32, out.Cols())
		if err := out.DownloadF32(vals); err != nil {
			t.Fatal(err)
		}
		return vals
	}
	if !slices.Equal(run(false), run(true)) {
		t.Fatal("slab growth changed logits")
	}
}

func TestMetalPagedAdmissionSharesPendingPrompts(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	for _, arch := range []string{"llama", "qwen35"} {
		t.Run(arch, func(t *testing.T) {
			t.Run("pair", func(t *testing.T) { checkPendingPrompts(t, arch, 2) })
			t.Run("branches", func(t *testing.T) { checkPendingPrompts(t, arch, 4) })
		})
	}
}

func checkPendingPrompts(t *testing.T, arch string, slots int) {
	t.Helper()
	// Each pair shares one extra page beyond the common root.
	const root = 2 * metalKVPageTokens
	const shared = root + metalKVPageTokens
	prefill := root + slots/2*metalKVPageTokens
	capacity := prefill + slots*metalKVPageTokens
	raw := batchPrefixFixture(t, arch, capacity)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, capacity, WithMetalKVPoolTokens(capacity))
	if err != nil {
		t.Fatal(err)
	}
	s, err := newBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, PrefillBatch: 48, Speculative: SpeculativeOff})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	// Queue all prompts before any leader publishes pages.
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	streams := make([]*BatchStream, slots)
	for i := range streams {
		prompt := make([]int, shared+3)
		for j := range prompt {
			prompt[j] = 1 + j%17
		}
		prompt[root] += i / 2
		prompt[shared] += i
		streams[i], err = s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
	}
	go s.run()
	defer s.Close()
	for _, stream := range streams {
		if _, err := stream.Next(ctx); err != nil {
			t.Fatal(err)
		}
		if _, err := stream.Next(ctx); err != io.EOF {
			t.Fatalf("stream completion: %v", err)
		}
	}
	s.Close()
	m := s.Metrics()
	if m.PrefillTokens != uint64(prefill+2*slots) || m.PrefillTokensReused != uint64(shared*slots-prefill) || m.PrefixCacheHits != uint64(slots-1) {
		t.Fatalf("unexpected sharing across %d prompts: %+v", slots, m)
	}
}

func TestMetalInitialPrefillTile(t *testing.T) {
	b := &batchedMetalDecoder{}
	if got := b.initialPrefillTile(257); got != metalBatchTile {
		t.Fatalf("unconfigured tile %d", got)
	}
	b.shortPrefillTile = 64
	for _, n := range []int{1, 63, 64, 127, 128, 192, 256, 320, 384, 448, 512, 513, 1024} {
		if got := b.initialPrefillTile(n); got != metalBatchTile {
			t.Errorf("%d rows: tile %d, want %d", n, got, metalBatchTile)
		}
	}
	for _, n := range []int{129, 159, 191, 193, 257, 319, 383, 449, 511} {
		if got := b.initialPrefillTile(n); got != 64 {
			t.Errorf("%d rows: tile %d, want 64", n, got)
		}
	}
}

func TestMetalShortPrefillContinuation(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 640, Dim: 256, Heads: 4, KVHeads: 1, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	for _, paged := range []bool{false, true} {
		var opts []MetalBatchOption
		if paged {
			opts = append(opts, WithMetalKVPoolTokens(640))
		}
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 640, opts...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(dec.Close)
		b := dec.(*batchedMetalDecoder)
		if b.shortPrefillTile != 0 {
			t.Fatal("enabled Qwen3 tuning on Llama")
		}
		b.shortPrefillTile = 64
		prompt := make([]int32, 511)
		for j := range prompt {
			prompt[j] = int32(1 + j*17%100)
		}
		run := func(n, chunk int) []float32 {
			t.Helper()
			seq := b.NewSequence()
			defer seq.Release()
			active := []gpudecode.BatchSequence{seq}
			for span := range slices.Chunk(prompt[:n], chunk) {
				if err := b.prefillBatchCache(active, [][]int32{span}); err != nil {
					t.Fatal(err)
				}
			}
			if seq.Len() != n {
				t.Fatalf("advanced %d tokens, want %d", seq.Len(), n)
			}
			logits, err := b.Logits(active, []int32{23})
			if err != nil {
				t.Fatal(err)
			}
			defer logits.Free()
			out := make([]float32, logits.Cols())
			if err := logits.DownloadF32(out); err != nil {
				t.Fatal(err)
			}
			return out
		}
		for _, n := range []int{129, 257, 511} {
			got, want := run(n, n), run(n, 64)
			if !slices.Equal(got, want) {
				t.Fatalf("paged=%v rows=%d: next logits differ from explicit chunks", paged, n)
			}
		}
	}
}

func TestMetalPagedDensePrivateTail(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const page = metalKVPageTokens
	raw := batchPrefixFixture(t, "llama", 3*page)
	for _, tc := range []struct {
		name  string
		q8    bool
		pages int
	}{
		{"f16", false, 4}, {"q8", true, 4}, {"q8q4", true, 4}, {"q8q4 next slab", true, metalKVSeedPages + 1}, {"full", false, 2},
		{"idle", false, 4}, {"idle Q8", true, 4}, {"q8q4 idle", true, 4},
		{"next slab", true, metalKVSeedPages + 1}, {"recorder error", false, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(tc.pages * page)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			if strings.HasPrefix(tc.name, "q8q4") {
				opts = append(opts, WithMetalKVQ8Q4())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 2*page, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, 2*page)
			input := make([]int32, len(ids))
			for i := range ids {
				ids[i] = i%29 + 1
				input[i] = int32(ids[i])
			}
			first := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{first}, [][]int32{input[:len(ids)-1]}); err != nil {
				t.Fatal(err)
			}
			first.RememberPrompt(ids[:len(ids)-1])
			readPagedLogits(t, b, first, input[len(ids)-1])
			first.RememberConsumed(ids)
			original := slices.Clone(b.paged.pages[first.slot])
			first.Release()
			if tc.pages > metalKVSeedPages {
				// The next free page belongs to a different slab.
				if err := b.paged.grow(b.model); err != nil {
					t.Fatal(err)
				}
			}
			idle := strings.Contains(tc.name, "idle")
			if idle {
				other := slices.Clone(ids)
				other[0] = 58
				rows := slices.Clone(input)
				rows[0] = 58
				spare := b.NewSequenceForPrompt(other).(*metalBatchSequence)
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{spare}, [][]int32{rows}); err != nil {
					t.Fatal(err)
				}
				spare.RememberPrompt(other)
				spare.Release()
				if len(b.paged.free) != 0 || b.paged.idle.Len() != 2 {
					t.Fatal("expected a full pool with two idle pages")
				}
			}
			if tc.name == "recorder error" {
				b.model.ops.newRecorder = func() (recorder, error) { return nil, errors.New("unavailable recorder") }
			}
			free := len(b.paged.free)
			branch := slices.Clone(ids)
			branch[len(ids)-1] = 57
			next := b.NewSequenceForPrompt(branch).(*metalBatchSequence)
			defer next.Release()
			if free == 0 && !idle || tc.name == "recorder error" {
				if next.Len() != page || len(b.paged.free) != free {
					t.Fatalf("fallback restored %d rows with %d free pages, want %d and %d", next.Len(), len(b.paged.free), page, free)
				}
				return
			}
			if next.Len() != len(ids)-1 {
				t.Fatalf("restored %d rows, want %d", next.Len(), len(ids)-1)
			}
			if tc.pages > metalKVSeedPages && b.paged.pages[next.slot][1] < metalKVSeedPages {
				t.Fatal("copy stayed in the seed slab")
			}
			got := readPagedLogits(t, b, next, 57)
			next.RememberConsumed(branch)
			if b.paged.pages[next.slot][1] == original[1] {
				t.Fatal("overwrote published page")
			}
			pages, _ := b.paged.matchPrefix(ids, false, "")
			if !slices.Equal(pages, original) {
				t.Fatal("lost original prefix")
			}
			cold := b.NewSequence()
			defer cold.Release()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{cold}, [][]int32{input[:len(ids)-1]}); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, readPagedLogits(t, b, cold, 57)) {
				t.Fatal("private tail changed logits")
			}
		})
	}
}

func TestMetalPagedDenseTailAcrossLiveSlots(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const page = metalKVPageTokens
	raw := batchPrefixFixture(t, "llama", 3*page)
	for _, tc := range []struct {
		name  string
		q8    bool
		pages int
		rows  int
	}{
		{"f16", false, 5, 64}, {"q8", true, 5, 64}, {"q8q4", true, 5, 64}, {"full", false, 2, 64},
		{"partial", false, 5, 47}, {"partial Q8", true, 5, 47}, {"partial full pool", false, 2, 47},
		{"idle", false, 3, 64}, {"idle Q8", true, 3, 64}, {"q8q4 idle", true, 3, 64},
		{"partial idle", false, 3, 47},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(tc.pages * page)}
			if tc.q8 {
				opts = append(opts, WithMetalKVQ8())
			}
			if strings.HasPrefix(tc.name, "q8q4") {
				opts = append(opts, WithMetalKVQ8Q4())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 3, 2*page, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			ids := make([]int, tc.rows)
			input := make([]int32, len(ids))
			for i := range ids {
				ids[i] = i%29 + 1
				input[i] = int32(ids[i])
			}
			first := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			defer first.Release()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{first}, [][]int32{input[:len(ids)-1]}); err != nil {
				t.Fatal(err)
			}
			first.RememberPrompt(ids[:len(ids)-1])
			want := readPagedLogits(t, b, first, input[len(ids)-1])
			if tc.rows == 2*page {
				first.RememberConsumed(ids)
				// An edit inside an active published page must copy it
				// before writing, or fall back if the pool is full.
				edited := slices.Clone(ids)
				edited[page+8]++
				fork := b.NewSequenceForPrompt(edited).(*metalBatchSequence)
				if tc.pages == 2 {
					if fork.Len() != page {
						t.Fatalf("full pool credited %d rows", fork.Len())
					}
				} else if fork.Len() != page+8 || b.paged.pages[first.slot][1] == b.paged.pages[fork.slot][1] {
					t.Fatal("edited prefix did not get a private copy")
				}
				fork.Release()
			}
			if tc.pages == 3 {
				spare := b.NewSequenceForPrompt(ids[1 : page+1]).(*metalBatchSequence)
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{spare}, [][]int32{input[1 : page+1]}); err != nil {
					t.Fatal(err)
				}
				spare.RememberPrompt(ids[1 : page+1])
				spare.Release()
				if len(b.paged.free) != 0 || b.paged.idle.Len() != 1 {
					t.Fatal("expected one idle page and no free pages")
				}
			}
			peer := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
			defer peer.Release()
			if tc.pages == 2 {
				if peer.Len() != page {
					t.Fatalf("full pool restored %d rows", peer.Len())
				}
				return
			}
			if peer.Len() != len(ids)-1 {
				t.Fatalf("restored %d rows, want %d", peer.Len(), len(ids)-1)
			}
			if b.paged.pages[first.slot][0] != b.paged.pages[peer.slot][0] || b.paged.pages[first.slot][1] == b.paged.pages[peer.slot][1] {
				t.Fatal("expected a shared first page and a private tail")
			}
			if !slices.Equal(readPagedLogits(t, b, peer, input[len(ids)-1]), want) {
				t.Fatal("copied tail changed logits")
			}
			branch := slices.Clone(ids)
			branch[page]++
			other := b.NewSequenceForPrompt(branch)
			defer other.Release()
			if other.Len() != page {
				t.Fatalf("unmatched tail reused %d rows", other.Len())
			}
		})
	}
}

func TestMetalPagedLiveTailAfterGreedyPrefill(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "llama", 64)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 64, WithMetalKVPoolTokens(128))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	ids := []int{1, 2, 3, 4, 5, 6}
	first := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
	defer first.Release()
	appendRows := func(rows []int32) {
		t.Helper()
		if _, err := b.Prefill([]gpudecode.BatchSequence{first}, [][]int32{rows}); err != nil {
			t.Fatal(err)
		}
	}
	check := func(prompt []int, want int) {
		t.Helper()
		peer := b.NewSequenceForPrompt(prompt)
		defer peer.Release()
		if got := peer.Len(); got != want {
			t.Fatalf("prompt %v reused %d rows, want %d", prompt, got, want)
		}
	}
	appendRows([]int32{1, 2, 3, 4, 5, 6})
	// Until the prompt is committed, no other slot may reuse it.
	check(ids, 0)
	first.RememberPrompt(ids)
	check(ids, len(ids)-1)
	check(append(slices.Clone(ids), 7), len(ids))
	check([]int{1, 2, 3, 4, 5, 0}, 0)
	// Refill the same positions after a rollback. A length check alone
	// cannot distinguish these rows from the original committed prompt.
	if err := b.truncateSequence(first, 3); err != nil {
		t.Fatal(err)
	}
	appendRows([]int32{9, 8, 7})
	check(ids, 0)
}

func TestMetalColdPromptTail(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = 96
	for _, arch := range []string{"llama", "qwen35"} {
		raw := batchPrefixFixture(t, arch, limit)
		for _, tc := range []struct {
			name         string
			rows, suffix int
			q8           bool
		}{
			{"first page", 14, 0, false}, {"partial", 46, 0, false}, {"q8", 46, 0, true}, {"last row", 63, 0, false},
			{"branch", 40, 23, false}, {"branch q8", 46, 17, true},
		} {
			t.Run(arch+"/"+tc.name, func(t *testing.T) {
				opts := []MetalBatchOption{WithMetalKVPoolTokens(3 * limit)}
				if tc.q8 {
					opts = append(opts, WithMetalKVQ8())
				}
				dec, err := NewBatchedMetalFromGGUF(raw, 3, limit, opts...)
				if err != nil {
					t.Fatal(err)
				}
				s, err := newBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true, Speculative: SpeculativeOff})
				if err != nil {
					dec.Close()
					t.Fatal(err)
				}
				ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
				defer cancel()
				prompt := make([]int, tc.rows+tc.suffix+1)
				for i := range prompt {
					prompt[i] = 1 + i%29
				}
				// Start all requests before the scheduler runs. They share the
				// prefix but need separate writable pages at the first difference.
				var streams [3]*BatchStream
				for i := range streams {
					prompt[tc.rows] = 41 + i
					streams[i], err = s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 1})
					if err != nil {
						dec.Close()
						t.Fatal(err)
					}
				}
				go s.run()
				defer s.Close()
				for i, stream := range streams {
					if _, err := stream.Next(ctx); err != nil {
						t.Fatal(err)
					}
					if _, err := stream.Next(ctx); err != io.EOF {
						t.Fatal(err)
					}
					want := 0
					if i > 0 {
						want = tc.rows
					}
					if got := stream.CachedPromptTokens(); got != want {
						t.Fatalf("request %d reused %d rows, want %d", i, got, want)
					}
				}
				s.Close()
				m := s.Metrics()
				if m.PrefillTokens != uint64(tc.rows+len(streams)*tc.suffix) || m.PrefillTokensReused != uint64(tc.rows*2) || m.PrefixCacheHits != 2 {
					t.Fatalf("unexpected prompt work: %+v", m)
				}
			})
		}
	}
}

func TestMetalColdTailWithoutSparePage(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const page = metalKVPageTokens
	raw := batchPrefixFixture(t, "llama", 2*page)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 2*page, WithMetalKVPoolTokens(2*page))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	history := make([]int, page+9)
	source := &scheduledBatchRequest{seq: b.NewSequence(), history: history, pos: len(history) - 1, reusePrompt: true}
	target := &scheduledBatchRequest{seq: b.NewSequence(), history: history, reusePrompt: true, stream: new(BatchStream)}
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{source.seq}, [][]int32{make([]int32, source.pos)}); err != nil {
		t.Fatal(err)
	}
	var step batchIteration
	for range 2 {
		if err := step.sharePromptPrefixes(b, []*scheduledBatchRequest{source, target}); err != nil {
			t.Fatal(err)
		}
		if target.pos != page || target.seq.Len() != page || target.stream.CachedPromptTokens() != page || step.metrics.PrefillTokensReused != page || step.metrics.PrefixCacheHits != 1 {
			t.Fatalf("fallback claimed uncommitted rows: pos=%d length=%d metrics=%+v", target.pos, target.seq.Len(), step.metrics)
		}
	}
}

// Compare simultaneous Qwen3 scoring and exact replay to an independent
// prefill followed by a single-row decode for every client.
func TestQwen3PromptPeers(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN3_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_QWEN3_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 16, 512)
	if !b.qwen3PromptPeers() {
		t.Fatal("requires mapped Qwen3 Q4_K")
	}
	checkPagedPromptPeers(t, b, nil)

	// Share four published KV pages between clients. Compare the
	// remaining work against one independent suffix at a time.
	prefix := make([]int, 4*metalKVPageTokens)
	tokens := make([]int32, len(prefix))
	for i := range prefix {
		prefix[i] = 100 + i
		tokens[i] = int32(prefix[i])
	}
	seq := b.NewSequenceForPrompt(prefix)
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
		t.Fatal(err)
	}
	seq.(*metalBatchSequence).RememberPrompt(prefix)
	seq.(*metalBatchSequence).RememberConsumed(prefix)
	seq.Release()
	checkPagedPromptPeers(t, b, prefix)
}

func TestMappedDensePromptPeers(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 4, 512)
	if b.denseSampleRows == 0 {
		t.Skip("requires mapped dense prompt scoring")
	}
	checkPagedPromptPeers(t, b, nil)
	prefix := make([]int, 128)
	for i := range prefix {
		prefix[i] = 100 + i
	}
	primeDenseHeader(t, b, prefix)
	checkPagedPromptPeers(t, b, prefix)
}

func checkPagedPromptPeers(t *testing.T, b *batchedMetalDecoder, prefix []int) {
	t.Helper()
	reserve := func(prompt []int) gpudecode.BatchSequence {
		t.Helper()
		seq := b.NewSequenceForPrompt(prompt)
		if seq == nil || seq.Len() != len(prefix) {
			t.Fatalf("expected %d cached rows", len(prefix))
		}
		return seq
	}
	var cases [][]int
	counts := []int{2, 4, 8, 16}
	lo, hi := 2, qwen3PromptLimit(len(prefix))
	mixed := slices.Repeat([]int{2, 4, 6, 8}, 4)
	if b.denseSampleRows > 0 {
		counts = []int{2, 3, 4}
		lo, hi = 3, 12
		mixed = []int{3, 5, 8, 12}
	}
	stride := hi + 2
	if len(prefix) == 0 {
		stride = 16
	}
	for _, count := range counts {
		for n := lo; n <= hi; n++ {
			cases = append(cases, slices.Repeat([]int{n}, count))
		}
	}
	cases = append(cases, mixed)
	for round, lengths := range cases {
		var groups [][]int32
		var prompts [][]int
		var want [][]float32
		var active []gpudecode.BatchSequence
		for i, n := range lengths {
			tokens := make([]int32, n)
			prompt := make([]int, n)
			for j := range n {
				prompt[j] = 1000 + round*1000 + i*stride + j
				tokens[j] = int32(prompt[j])
			}
			prompt = append(slices.Clone(prefix), prompt...)
			seq := reserve(prompt)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[:n-1]}); err != nil {
				t.Fatal(err)
			}
			want = append(want, readPagedLogits(t, b, seq, tokens[n-1]))
			seq.Release()
			groups = append(groups, tokens)
			prompts = append(prompts, prompt)
		}
		for _, p := range prompts {
			active = append(active, reserve(p))
		}
		// Match the parent scheduler's batch geometry for the first
		// draw. Grouped and standalone projection widths can round
		// differently. Replay still uses the standalone reference.
		var data, grouped []float32
		if b.model.d == 4096 || b.denseSampleRows > 0 {
			last := make([]int32, len(groups))
			prefixes := make([][]int32, len(groups))
			for i, g := range groups {
				last[i], prefixes[i] = g[len(g)-1], g[:len(g)-1]
			}
			if err := b.prefillBatchCache(active, prefixes); err != nil {
				t.Fatal(err)
			}
			if b.model.d == 4096 {
				for i, seq := range active {
					seq.(*metalBatchSequence).RememberPrompt(prompts[i][:len(prefix)+len(prefixes[i])])
				}
			}
			data = batchLogits(t, b, active, last)
			if b.denseSampleRows > 0 {
				grouped = data
				for _, seq := range active {
					seq.Release()
				}
				for i, p := range prompts {
					active[i] = reserve(p)
				}
			}
		}
		if b.model.d != 4096 {
			_, scores, err := b.selectedStep(active, groups, 0, false, nil)
			if err != nil {
				t.Fatal(err)
			}
			data = make([]float32, len(active)*scores.Cols())
			err = scores.DownloadF32(data)
			scores.Free()
			if err != nil {
				t.Fatal(err)
			}
			for i, seq := range active {
				seq.(*metalBatchSequence).RememberPrompt(prompts[i])
			}
		}
		width := len(data) / len(active)
		for i, seq := range active {
			ref := want[i]
			if grouped != nil {
				ref = grouped[i*width:][:width]
			}
			checkMLX4Distribution(t, data[i*width:][:width], ref, round, i)
			seq.(*metalBatchSequence).RememberConsumed(prompts[i])
			seq.Release()
		}
		for i, p := range prompts {
			seq := b.NewSequenceForPrompt(p)
			if seq.Len() != len(p)-1 {
				t.Fatalf("prompt %d restored %d rows", i, seq.Len())
			}
			checkMLX4Distribution(t, readPagedLogits(t, b, seq, int32(p[len(p)-1])), want[i], round, i)
			seq.Release()
		}
	}
}

// Queue the entire burst before starting the scheduler so every follower
// must wait for the same leader. Give each branch a different suffix.
func TestDenseFirstPageFork(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 16, 512)
	minShared, short, limit := 8, 0, metalKVPageTokens-1
	if b.qwen3PromptPeers() && b.model.d == 4096 {
		minShared, short, limit = 8, 13, 17
	}
	if b.minSharedRows != minShared || b.shortForkRows != short || b.firstPageRows != limit {
		t.Fatalf("minimum/short/limit %d/%d/%d, want %d/%d/%d", b.minSharedRows, b.shortForkRows, b.firstPageRows, minShared, short, limit)
	}
	checkDensePageForks(t, b, 0)
}

func TestDenseSecondPageFork(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 16, 512)
	checkDensePageForks(t, b, metalKVPageTokens)
}

func checkDensePageForks(t *testing.T, b *batchedMetalDecoder, base int) {
	t.Helper()
	for tail := 8; tail < metalKVPageTokens; tail++ {
		shared := base + tail
		count := 4
		if tail == 8 || tail == 31 {
			count = 16
		}
		prompts := make([][]int, count)
		for i := range prompts {
			p := make([]int, shared+3+i%4)
			for j := range p {
				p[j] = 1000 + shared*100 + j
				if j >= shared {
					p[j] += 10000 + i*10
				}
			}
			prompts[i] = p
		}
		checkDensePageFork(t, b, shared, prompts)
	}
}

// These bursts had close token decisions in the 8B sweeps.
// Keep their real token IDs and admission order when changing the split.
func TestQwen3FirstPageDecisions(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN3_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_QWEN3_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 16, 512)
	if !b.qwen3PromptPeers() || b.model.d != 4096 {
		t.Skip("requires Qwen3-8B Q4_K_M")
	}
	arrays := [][]int{
		{32, 14689, 6522, 3790, 28051, 6265, 11, 30801, 11, 321, 12266, 30459, 13, 39132, 82, 3150, 33606, 11, 9403, 854, 11, 5640, 5821, 11, 321, 279, 1324, 314, 6522, 20406},
		{2, 5805, 15015, 271, 58},
		{1662, 37158, 271, 464, 318},
	}
	for _, tc := range []struct{ shared, burst, count int }{{31, 26, 4}, {16, 32, 16}, {27, 37, 8}, {19, 63, 16}, {24, 65, 16}} {
		prompts := make([][]int, tc.count)
		for i := range prompts {
			p := []int{1000 + 100*tc.burst}
			p = append(p, arrays[0][:tc.shared-1]...)
			p = append(p, 20000+100*tc.burst+i)
			prompts[i] = append(p, arrays[(i+tc.burst)%3][:2+i%4]...)
		}
		checkDensePageFork(t, b, tc.shared, prompts)
	}
}

// Fill the pool with complete, published pages before admitting the
// burst. The leader uses idle pages, leaving no free page for a copy.
func TestDenseForkFullPool(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	const clients, contextSize, shared = 16, 128, 95
	b := openDenseReplayBatch(t, path, clients, contextSize)
	prompts := make([][]int, clients)
	for i := range prompts {
		p := make([]int, shared+3+i)
		for j := range p {
			p[j] = 100 + j
		}
		p[shared] += 1000 + i
		prompts[i] = p
	}
	want := denseForkReference(t, b, prompts)
	for i := range clients {
		p := make([]int, contextSize)
		tokens := make([]int32, len(p))
		for j := range p {
			p[j] = 2000 + i*contextSize + j
			tokens[j] = int32(p[j])
		}
		seq := b.NewSequenceForPrompt(p).(*metalBatchSequence)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(p)
		seq.Release()
	}
	pool := b.paged
	if len(pool.free) != 0 || pool.idle.Len() != pool.layout.pages {
		t.Fatalf("free %d, idle %d, capacity %d", len(pool.free), pool.idle.Len(), pool.layout.pages)
	}
	checkDenseForkScores(t, b, shared, prompts, want)
}

func checkDensePageFork(t *testing.T, b *batchedMetalDecoder, shared int, prompts [][]int) {
	t.Helper()
	checkDenseForkScores(t, b, shared, prompts, denseForkReference(t, b, prompts))
}

func denseForkReference(t *testing.T, b *batchedMetalDecoder, prompts [][]int) [][]float32 {
	t.Helper()
	want := make([][]float32, len(prompts))
	for i, p := range prompts {
		tokens := make([]int32, len(p)-1)
		for j := range tokens {
			tokens[j] = int32(p[j])
		}
		seq := b.NewSequence()
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
			t.Fatal(err)
		}
		want[i] = readPagedLogits(t, b, seq, int32(p[len(p)-1]))
		seq.Release()
	}
	return want
}

func checkDenseForkScores(t *testing.T, b *batchedMetalDecoder, shared int, prompts [][]int, want [][]float32) {
	t.Helper()
	cached := make([]int, len(prompts))
	if shared >= b.minSharedRows {
		rows := shared
		if shared < metalKVPageTokens {
			rows = min(shared, b.firstPageRows)
			if b.firstPageRows == 17 && shared < 17 {
				rows = min(rows, 13)
			}
		}
		for i := 1; i < len(cached); i++ {
			cached[i] = rows
		}
	}
	checkDenseForkLengths(t, b, prompts, want, cached)
}

func TestDenseNestedPrompts(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 8, 512)
	for _, short := range []int{40, 56, 60, 80, 120} {
		var prompts [][]int
		var cached []int
		for _, extra := range []int{2, 4, 0, 7, 5, 3, 6, 1} {
			n := short + extra
			ids := make([]int, n+1)
			for j := range n {
				ids[j] = 1000 + short*100 + j
			}
			ids[n] = 13
			prompts = append(prompts, ids)
			if extra == 7 {
				n = 0
			}
			cached = append(cached, n)
		}
		checkDenseForkLengths(t, b, prompts, denseForkReference(t, b, prompts), cached)
	}
}

func TestDenseNestedPromptGroups(t *testing.T) {
	checkNestedPromptGroups(t, 0, false)
}

func TestDenseNestedCachedHeader(t *testing.T) {
	checkNestedPromptGroups(t, 64, true)
}

func TestDenseNestedColdHeader(t *testing.T) {
	checkNestedPromptGroups(t, 64, false)
}

func TestDenseNestedPartialHeader(t *testing.T) {
	checkNestedPromptGroups(t, 76, false)
}

func primeDenseHeader(t testing.TB, b *batchedMetalDecoder, ids []int) {
	t.Helper()
	tokens := make([]int32, len(ids))
	for i, id := range ids {
		tokens[i] = int32(id)
	}
	s := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
	defer s.Release()
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{tokens[s.Len():]}); err != nil {
		t.Fatal(err)
	}
	s.RememberPrompt(ids)
	s.RememberConsumed(ids)
}

func checkNestedPromptGroups(t *testing.T, header int, prime bool) {
	t.Helper()
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 8, 512)
	lengths := []int{44, 56, 62, 80, 120}
	if header >= metalKVPageTokens && !prime {
		for _, suffix := range []int{8, 12, 16, 24, 31} {
			length := header%metalKVPageTokens + suffix
			if length%metalKVPageTokens >= 8 {
				lengths = append(lengths, length)
			}
		}
	}
	for _, length := range lengths {
		short := length - header%metalKVPageTokens
		var prompts [][]int
		var cached []int
		for i, extra := range []int{1, 3, 2, 1, 3, 0, 0, 2} {
			n := header + short + extra
			ids := make([]int, n+1)
			for j := range n {
				ids[j] = 1000 + short*100 + j
			}
			ids[header] += i % 2
			ids[n] = 13
			prompts = append(prompts, ids)
			if extra == 3 {
				n = header
			}
			cached = append(cached, n)
		}
		want := denseForkReference(t, b, prompts)
		if prime {
			primeDenseHeader(t, b, prompts[0][:header])
		} else {
			// The first request computed the shared header itself.
			cached[0] -= header
		}
		checkDenseForkLengths(t, b, prompts, want, cached)
	}
}

func checkDenseForkLengths(t *testing.T, b *batchedMetalDecoder, prompts [][]int, want [][]float32, cached []int) {
	t.Helper()
	s, err := newBatchScheduler(b, BatchSchedulerConfig{ReusePrompt: true, Speculative: SpeculativeOff})
	if err != nil {
		t.Fatal(err)
	}
	s.borrowed = true
	samplers := make([]prefixProbeSampler, len(prompts))
	streams := make([]*BatchStream, len(prompts))
	for i, p := range prompts {
		streams[i], err = s.Submit(t.Context(), BatchRequest{Prompt: p, MaxNew: 1, Sampler: &samplers[i]})
		if err != nil {
			t.Fatal(err)
		}
	}
	go s.run()
	defer s.Close()
	for i, st := range streams {
		if _, err := st.Next(t.Context()); err != nil {
			t.Fatal(err)
		}
		if _, err := st.Next(t.Context()); err != io.EOF {
			t.Fatalf("stream ended with %v", err)
		}
		if st.CachedPromptTokens() != cached[i] {
			t.Fatalf("prompt %d client %d cached %d, want %d", len(prompts[i]), i, st.CachedPromptTokens(), cached[i])
		}
		scores := samplers[i].logits
		if len(scores) != len(want[i]) {
			t.Fatalf("got %d scores, want %d", len(scores), len(want[i]))
		}
		got := make([]float32, len(scores))
		for j, v := range scores {
			got[j] = float32(v)
		}
		checkMLX4Distribution(t, got, want[i], cached[i], i)
	}
}

// Queue the entire burst to separate the scheduler's work from HTTP
// arrival timing. Distinct suffix lengths used to round the fork down
// to the preceding page. Each trial starts with a new first token.
func BenchmarkDensePromptForkTail(b *testing.B) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		b.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	const clients = 16
	d := openDenseReplayBatch(b, path, clients, 512)
	if d.firstPageRows == 0 {
		b.Fatal("requires a measured dense Q4_K model")
	}
	seed := 1000
	for _, tc := range []struct {
		name   string
		shared int
	}{
		{"second", 56}, {"third", 95}, {"eighth", 255},
	} {
		for _, mode := range []string{"pages", "tail"} {
			b.Run(tc.name+"/"+mode, func(b *testing.B) {
				limit := d.firstPageRows
				defer func() { d.firstPageRows = limit }()
				if mode == "pages" {
					d.firstPageRows = 0
				}
				var rows uint64
				for b.Loop() {
					s, err := newBatchScheduler(d, BatchSchedulerConfig{ReusePrompt: true, Speculative: SpeculativeOff})
					if err != nil {
						b.Fatal(err)
					}
					s.borrowed = true
					seed++
					var streams [clients]*BatchStream
					for i := range streams {
						p := make([]int, tc.shared+3+i)
						p[0] = seed
						p[tc.shared] = 100 + i
						streams[i], err = s.Submit(b.Context(), BatchRequest{Prompt: p, MaxNew: 1})
						if err != nil {
							b.Fatal(err)
						}
					}
					go s.run()
					for _, st := range streams {
						if _, err := st.Next(b.Context()); err != nil {
							s.Close()
							b.Fatal(err)
						}
					}
					s.Close()
					m := s.Metrics()
					// Later steps can pick up a committed tail in either
					// mode. Under pressure only full pages may be available.
					minimum := (clients - 1) * (tc.shared - tc.shared%metalKVPageTokens)
					total := clients*(tc.shared+2) + clients*(clients-1)/2
					if m.PrefillTokensReused < uint64(minimum) || m.PrefillTokensReused > uint64((clients-1)*tc.shared) ||
						m.PrefillTokens+m.PrefillTokensReused != uint64(total) {
						b.Fatalf("unexpected row accounting: %+v", m)
					}
					rows += m.PrefillTokens
				}
				b.ReportMetric(float64(rows)/float64(b.N), "prefill-rows/op")
			})
		}
	}
}

func TestMetalForkRecyclesIdlePage(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const page = metalKVPageTokens
	raw := batchPrefixFixture(t, "llama", 3*page)
	for _, storage := range []string{"f16", "q8", "q8q4"} {
		t.Run(storage, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(3 * page)}
			switch storage {
			case "q8":
				opts = append(opts, WithMetalKVQ8())
			case "q8q4":
				opts = append(opts, WithMetalKVQ8Q4())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 2*page, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			prefill := func(n, id int) *metalBatchSequence {
				t.Helper()
				prompt := make([]int, n)
				tokens := make([]int32, n)
				for i := range prompt {
					prompt[i] = id + i%17
					tokens[i] = int32(prompt[i])
				}
				seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
				if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
					t.Fatal(err)
				}
				seq.RememberPrompt(prompt)
				return seq
			}
			src := prefill(page+16, 1)
			defer src.Release()
			old := prefill(page, 31)
			victim := b.paged.pages[old.slot][0]
			old.Release()
			dst := b.NewSequence().(*metalBatchSequence)
			defer dst.Release()
			if len(b.paged.free) != 0 || b.paged.idle.Len() != 1 {
				t.Fatal("expected one idle page and no free pages")
			}
			if err := b.forkPromptPrefixes([]promptPrefixFork{{src, dst, src.Len()}}); err != nil {
				t.Fatal(err)
			}
			if dst.Len() != src.Len() || b.paged.pages[dst.slot][1] != victim || b.paged.pageCache[victim] != nil {
				t.Fatal("follower did not get a private tail from the idle page")
			}
			want := readPagedLogits(t, b, src, 53)
			if got := readPagedLogits(t, b, dst, 53); !slices.Equal(got, want) {
				t.Fatal("recycled page changed logits")
			}
		})
	}
}

// Publish enough unrelated prompts to fill the pool, then replay the
// newest half together. Each needs a private writable sampling row.
func TestDenseReplayFullPool(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	const clients, rows = 8, 2 * metalKVPageTokens
	b := openDenseReplayBatch(t, path, clients, 2*rows)
	var prompts [][]int
	var want [][]float32
	var last []int32
	for i := range 2 * clients {
		p := make([]int, rows)
		tokens := make([]int32, rows)
		for j := range p {
			p[j] = 1000 + i*rows + j
			tokens[j] = int32(p[j])
		}
		seq := b.NewSequenceForPrompt(p).(*metalBatchSequence)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[:rows-1]}); err != nil {
			t.Fatal(err)
		}
		scores := readPagedLogits(t, b, seq, tokens[rows-1])
		seq.RememberPrompt(p)
		seq.Release()
		if i >= clients {
			prompts = append(prompts, p)
			want = append(want, scores)
			last = append(last, tokens[rows-1])
		}
	}
	pool := b.paged
	if len(pool.free) != 0 || pool.idle.Len() != pool.layout.pages {
		t.Fatalf("free %d, idle %d, capacity %d", len(pool.free), pool.idle.Len(), pool.layout.pages)
	}
	var active []gpudecode.BatchSequence
	for i, p := range prompts {
		seq := b.NewSequenceForPrompt(p)
		if seq == nil || seq.Len() != rows-1 {
			t.Fatalf("prompt %d did not recover its private tail", i)
		}
		defer seq.Release()
		active = append(active, seq)
	}
	scores := batchLogits(t, b, active, last)
	width := len(scores) / len(active)
	for i, p := range prompts {
		checkMLX4Distribution(t, scores[i*width:][:width], want[i], rows, i)
		pages, _ := pool.matchPrefix(p, false, "")
		if len(pages) != 2 || pages[1] == pool.pages[active[i].(*metalBatchSequence).slot][1] {
			t.Fatalf("prompt %d lost or overwrote its published page", i)
		}
	}
}

// Keep each original in its own idle slot. Changing the suffix must
// preserve the published pages while restoring the exact common rows.
func TestDenseEditedTailFullPool(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	const clients, rows = 8, 2 * metalKVPageTokens
	b := openDenseReplayBatch(t, path, clients, 2*rows)
	edits := []int{1, 2, 4, 8, 12, 16, 24, 31}
	originals := make([][]int, clients)
	branches := make([][]int, clients)
	for i, n := range edits {
		p := make([]int, rows)
		for j := range p {
			p[j] = 1000 + i*rows + j
		}
		originals[i] = p
		branches[i] = slices.Clone(p)
		for j := rows - n; j < rows; j++ {
			branches[i][j] += 2000
		}
	}
	want := denseForkReference(t, b, branches)
	for i := range 2 * clients {
		p := slices.Clone(originals[i%clients])
		if i < clients {
			p[0] += 4000
		}
		seq := b.NewSequenceForPrompt(p).(*metalBatchSequence)
		tokens := make([]int32, rows)
		for j, v := range p {
			tokens[j] = int32(v)
		}
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(p)
		if i >= clients {
			seq.RememberConsumed(p)
		}
		seq.Release()
	}
	pool := b.paged
	if len(pool.free) != 0 || pool.idle.Len() != 2*clients {
		t.Fatalf("free %d, idle %d", len(pool.free), pool.idle.Len())
	}
	for i, p := range branches {
		seq := b.NewSequenceForPrompt(p).(*metalBatchSequence)
		defer seq.Release()
		n := rows - edits[i]
		if seq.Len() != n {
			t.Fatalf("edit %d restored %d rows, want %d", edits[i], seq.Len(), n)
		}
		if n < rows-1 {
			tokens := make([]int32, rows-n-1)
			for j := range tokens {
				tokens[j] = int32(p[n+j])
			}
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
				t.Fatal(err)
			}
		}
		checkMLX4Distribution(t, readPagedLogits(t, b, seq, int32(p[rows-1])), want[i], n, i)
		pages, _ := pool.matchPrefix(originals[i], false, "")
		if len(pages) != 2 || pages[1] == pool.pages[seq.slot][1] {
			t.Fatal("lost or overwrote original page")
		}
	}
}

// Force an unrelated request through the only slot between visits.
// Check both the sampling logits and the next step after rewriting KV.
func TestDenseDisplacedPromptTail(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 1, 1024)
	for _, n := range []int{8, 16, 24, 31, 32, 40, 48, 56, 63, 64, 80} {
		p := make([]int, n+3)
		tokens := make([]int32, len(p))
		for j := range p {
			p[j] = 1000 + 100*n + j
			tokens[j] = int32(p[j])
		}
		seq := b.NewSequenceForPrompt(p[:n]).(*metalBatchSequence)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[:n-1]}); err != nil {
			t.Fatal(err)
		}
		seq.RememberPrompt(p[:n-1])
		want := readPagedLogits(t, b, seq, tokens[n-1])
		after := readPagedLogits(t, b, seq, tokens[n])
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[n+1:]}); err != nil {
			t.Fatal(err)
		}
		seq.RememberConsumed(p)
		seq.Release()
		for round := range 2 {
			b.NewSequenceForPrompt([]int{7, 9}).Release()
			next := b.NewSequenceForPrompt(p[:n]).(*metalBatchSequence)
			if next.Len() != n-1 {
				t.Fatalf("prompt %d round %d restored %d rows", n, round, next.Len())
			}
			next.RememberPrompt(p[:n-1])
			if !slices.Equal(readPagedLogits(t, b, next, tokens[n-1]), want) || !slices.Equal(readPagedLogits(t, b, next, tokens[n]), after) {
				t.Fatalf("prompt %d round %d changed logits", n, round)
			}
			next.RememberConsumed(p[:n+1])
			next.Release()
		}
	}
}

// Compare an extension after displacement with full prefill. The old
// generation diverges immediately after the shared prompt.
func TestDenseDisplacedExtension(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 1, 1024)
	for round, n := range []int{8, 16, 24, 31, 40, 48, 56, 63, 80, 95, 16, 31, 48, 63, 80, 95} {
		extra := 5
		if round >= 10 {
			extra = 40
		}
		next := make([]int, n+extra)
		for j := range next {
			next[j] = 1000 + 200*round + j
		}
		want := denseForkReference(t, b, [][]int{next})[0]
		old := slices.Clone(next[:n+3])
		tokens := make([]int32, len(old))
		for j := range old {
			if j >= n {
				old[j] += 10000
			}
			tokens[j] = int32(old[j])
		}
		s := b.NewSequenceForPrompt(old[:n]).(*metalBatchSequence)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{tokens[:n-1]}); err != nil {
			t.Fatal(err)
		}
		s.RememberPrompt(old[:n-1])
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{tokens[n-1:]}); err != nil {
			t.Fatal(err)
		}
		s.RememberConsumed(old)
		s.Release()
		b.NewSequenceForPrompt([]int{7, 9}).Release()
		seq := b.NewSequenceForPrompt(next)
		keep := n - 1
		if len(old)/metalKVPageTokens > keep/metalKVPageTokens {
			keep = n // Generation published the page containing the last prompt row.
		}
		if seq.Len() != keep {
			t.Fatalf("prompt %d restored %d rows, want %d", n, seq.Len(), keep)
		}
		suffix := make([]int32, len(next)-keep-1)
		for j := range suffix {
			suffix[j] = int32(next[keep+j])
		}
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{suffix}); err != nil {
			t.Fatal(err)
		}
		got := readPagedLogits(t, b, seq, int32(next[len(next)-1]))
		seq.Release()
		checkMLX4Distribution(t, got, want, n, extra)
	}
}

// Compare scoring inside the prompt pass with a standalone decode.
// Replay must still restore the prefix before the final sampling row.
func TestQwen3SecondTileScores(t *testing.T) {
	var widths []int
	for n := 65; n <= 128; n++ {
		if n%16 != 1 {
			widths = append(widths, n)
		}
	}
	checkQwen3PromptScores(t, widths)
}

func TestQwen3ProjectionTailScores(t *testing.T) {
	checkQwen3PromptScores(t, []int{24, 25, 26, 27, 32, 33, 34, 35, 40, 41, 42, 48, 49, 50, 56, 57, 58})
}

func checkQwen3PromptScores(t *testing.T, widths []int) {
	t.Helper()
	path := os.Getenv("GOAI_TEST_QWEN3_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_QWEN3_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 1, 512)
	if !b.qwen3PromptPeers() {
		t.Fatal("requires mapped Qwen3 Q4_K")
	}
	checkDensePromptScores(t, b, widths, 0)
}

func TestMappedDensePromptScores(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 1, 512)
	if b.denseSampleRows == 0 {
		t.Skip("requires mapped Phi-4 Mini, Granite 4.2 3B or Qwen2.5-Coder 7B Q4_K_M")
	}
	var widths []int
	for n := 3; n <= 64; n++ {
		widths = append(widths, n)
	}
	for _, pos := range []int{0, 64} {
		checkDensePromptScores(t, b, widths, pos)
	}
}

func checkDensePromptScores(t *testing.T, b *batchedMetalDecoder, widths []int, pos int) {
	t.Helper()
	prefix := make([]int, pos)
	for j := range prefix {
		prefix[j] = 100 + j
	}
	if pos > 0 {
		primeDenseHeader(t, b, prefix)
	}
	for _, rows := range widths {
		n := pos + rows
		if !b.predictPrompt(rows, pos, false) {
			t.Fatalf("expected joint prompt scoring at %d rows", n)
		}
		prompt := make([]int, n)
		tokens := make([]int32, n)
		for j := range prompt {
			prompt[j] = 1000 + (17*j+301*n)%8192
			if j < pos {
				prompt[j] = prefix[j]
			}
			tokens[j] = int32(prompt[j])
		}
		cold := b.NewSequenceForPrompt(prompt)
		if cold.Len() != pos {
			t.Fatalf("%d tokens restored %d rows before standalone decode, want %d", n, cold.Len(), pos)
		}
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{cold}, [][]int32{tokens[pos : n-1]}); err != nil {
			t.Fatal(err)
		}
		want := readPagedLogits(t, b, cold, tokens[n-1])
		cold.Release()
		seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		if seq.Len() != pos {
			t.Fatalf("unexpected cached rows at length %d", n)
		}
		_, scores, err := b.prefill([]gpudecode.BatchSequence{seq}, [][]int32{tokens[pos:]}, prefillScores, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := make([]float32, scores.Cols())
		err = scores.DownloadF32(got)
		scores.Free()
		if err != nil {
			t.Fatal(err)
		}
		checkMLX4Distribution(t, got, want, n, 0)
		seq.RememberPrompt(prompt)
		seq.RememberConsumed(prompt)
		seq.Release()
		replay := b.NewSequenceForPrompt(prompt)
		if replay.Len() != n-1 {
			t.Fatalf("%d tokens restored %d rows", n, replay.Len())
		}
		checkMLX4Distribution(t, readPagedLogits(t, b, replay, tokens[n-1]), want, n, 1)
		replay.Release()
	}
}

// A displaced page may still hold the old continuation past the edit.
// Compare the edited suffix and the next decode against full prefill.
func TestDenseDisplacedEdit(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 1, 1024)
	for round, n := range []int{16, 24, 31, 32, 48, 56, 63, 64, 80, 95, 96, 127, 128, 257} {
		edit := n - 3
		if round%2 != 0 {
			edit = n - 7
		}
		prompt := make([]int, n)
		old := make([]int, n+3)
		tokens := make([]int32, len(old))
		for j := range old {
			old[j] = 1000 + round*400 + j
			tokens[j] = int32(old[j])
		}
		copy(prompt, old)
		prompt[edit] += 10000
		want := denseForkReference(t, b, [][]int{prompt, append(slices.Clone(prompt), 17)})
		s := b.NewSequenceForPrompt(old[:n]).(*metalBatchSequence)
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{tokens[:n-1]}); err != nil {
			t.Fatal(err)
		}
		s.RememberPrompt(old[:n-1])
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{s}, [][]int32{tokens[n-1:]}); err != nil {
			t.Fatal(err)
		}
		s.RememberConsumed(old)
		s.Release()
		b.NewSequenceForPrompt([]int{7, 9}).Release()
		next := b.NewSequenceForPrompt(prompt)
		if next.Len() != edit {
			t.Fatalf("prompt %d restored %d rows, want %d", n, next.Len(), edit)
		}
		tokens[edit] = int32(prompt[edit])
		if err := b.prefillBatchCache([]gpudecode.BatchSequence{next}, [][]int32{tokens[edit : n-1]}); err != nil {
			t.Fatal(err)
		}
		checkMLX4Distribution(t, readPagedLogits(t, b, next, tokens[n-1]), want[0], n, 0)
		checkMLX4Distribution(t, readPagedLogits(t, b, next, 17), want[1], n, 1)
		next.Release()
	}
}

// Give each client a different branch in the same page, rotate all
// slots, then resume branches in reverse order after a later edit.
func TestDenseDisplacedBranches(t *testing.T) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	const clients = 8
	b := openDenseReplayBatch(t, path, clients, 512)
	for _, n := range []int{24, 32, 63, 88} {
		old := make([][]int, clients)
		prompts := make([][]int, clients)
		var refs [][]int
		for i := range clients {
			row := make([]int, n)
			for j := range row {
				row[j] = 1000 + n*100 + j
			}
			row[(n-1)/metalKVPageTokens*metalKVPageTokens+8] += i
			old[i] = slices.Clone(row)
			row[n-5] += 10000
			prompts[i] = row
			refs = append(refs, row, append(slices.Clone(row), 17))
		}
		want := denseForkReference(t, b, refs)
		active := make([]gpudecode.BatchSequence, clients)
		for i := range active {
			active[i] = b.NewSequenceForPrompt(old[i])
		}
		for i, seq := range active {
			tokens := make([]int32, n)
			for j, id := range old[i] {
				tokens[j] = int32(id)
			}
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
				t.Fatal(err)
			}
			s := seq.(*metalBatchSequence)
			s.RememberPrompt(old[i])
			s.RememberConsumed(old[i])
			s.Release()
		}
		for i := range active {
			active[i] = b.NewSequenceForPrompt([]int{7, 9 + i})
		}
		for _, seq := range active {
			seq.Release()
		}
		for i := clients - 1; i >= 0; i-- {
			row := prompts[i]
			seq := b.NewSequenceForPrompt(row)
			if seq.Len() != n-5 {
				t.Fatalf("branch %d of length %d matched %d rows", i, n, seq.Len())
			}
			tokens := make([]int32, 4)
			for j := range tokens {
				tokens[j] = int32(row[n-5+j])
			}
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
				t.Fatal(err)
			}
			checkMLX4Distribution(t, readPagedLogits(t, b, seq, int32(row[n-1])), want[2*i], n, i)
			checkMLX4Distribution(t, readPagedLogits(t, b, seq, 17), want[2*i+1], n, i)
			seq.Release()
		}
	}
}

// Queue the entire burst before starting the scheduler so arrival
// timing cannot hide redundant work inside the final shared page.
func BenchmarkDenseNestedPrompts(b *testing.B) {
	benchmarkDenseNestedPrompts(b, 1, 0, false)
}

func BenchmarkDenseNestedPromptGroups(b *testing.B) {
	benchmarkDenseNestedPrompts(b, 2, 0, false)
}

func BenchmarkDenseNestedCachedHeader(b *testing.B) {
	benchmarkDenseNestedPrompts(b, 2, 64, true)
}

func BenchmarkDenseNestedPartialHeader(b *testing.B) {
	benchmarkDenseNestedPrompts(b, 2, 76, false)
}

func BenchmarkDenseNestedColdHeader(b *testing.B) {
	benchmarkDenseNestedPrompts(b, 2, 64, false)
}

func benchmarkDenseNestedPrompts(b *testing.B, groups, header int, prime bool) {
	path := os.Getenv("GOAI_TEST_DENSE_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		b.Skip("requires M2 Pro and GOAI_TEST_DENSE_Q4_K")
	}
	const clients = 8
	d := openDenseReplayBatch(b, path, clients, 512)
	seed := 1000
	type shape struct {
		name  string
		short int
	}
	shapes := []shape{{"second", 56}, {"third", 80}, {"fourth", 120}}
	if header == 64 && !prime {
		shapes = append(shapes, shape{"eight", 8}, shape{"sixteen", 16}, shape{"tail", 31})
	}
	for _, tc := range shapes {
		b.Run(tc.name, func(b *testing.B) {
			// Keep total prompt lengths fixed as the header moves inside a page.
			short := tc.short - header%metalKVPageTokens
			if prime {
				primeDenseHeader(b, d, make([]int, header))
			}
			var rows uint64
			for b.Loop() {
				s, err := newBatchScheduler(d, BatchSchedulerConfig{ReusePrompt: true, Speculative: SpeculativeOff})
				if err != nil {
					b.Fatal(err)
				}
				s.borrowed = true
				seed += groups
				var streams [clients]*BatchStream
				for i := range streams {
					p := make([]int, header+short+i/groups+1)
					p[header], p[len(p)-1] = seed+i%groups, 13
					if header > 0 && !prime {
						p[0] = seed
					}
					streams[i], err = s.Submit(b.Context(), BatchRequest{Prompt: p, MaxNew: 1})
					if err != nil {
						b.Fatal(err)
					}
				}
				go s.run()
				for _, st := range streams {
					if _, err := st.Next(b.Context()); err != nil {
						s.Close()
						b.Fatal(err)
					}
				}
				s.Close()
				m := s.Metrics()
				if m.PrefillTokens+m.PrefillTokensReused != uint64(clients*(header+short)+clients*(clients/groups-1)/2) {
					b.Fatalf("unexpected row accounting: %+v", m)
				}
				rows += m.PrefillTokens
			}
			b.ReportMetric(float64(rows)/float64(b.N), "prefill-rows/op")
		})
	}
}

// A leader can occupy the entire seed allocation without exhausting
// the pool. The follower's writable page then lives in the next slab.
func TestMetalForkGrows(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	const limit = metalKVSeedPages * metalKVPageTokens
	raw := batchPrefixFixture(t, "llama", limit)
	for _, storage := range []string{"f16", "q8", "q8q4"} {
		t.Run(storage, func(t *testing.T) {
			opts := []MetalBatchOption{WithMetalKVPoolTokens(limit + metalKVPageTokens)}
			switch storage {
			case "q8":
				opts = append(opts, WithMetalKVQ8())
			case "q8q4":
				opts = append(opts, WithMetalKVQ8Q4())
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, limit, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			b := dec.(*batchedMetalDecoder)
			src := b.NewSequence().(*metalBatchSequence)
			defer src.Release()
			tokens := make([]int32, limit-16)
			for i := range tokens {
				tokens[i] = int32(i%29 + 1)
			}
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{src}, [][]int32{tokens}); err != nil {
				t.Fatal(err)
			}
			dst := b.NewSequence().(*metalBatchSequence)
			defer dst.Release()
			if len(b.paged.free) != 0 || len(b.paged.refs) != metalKVSeedPages {
				t.Fatal("expected a full seed slab")
			}
			if err := b.forkPromptPrefixes([]promptPrefixFork{{src, dst, src.Len()}}); err != nil {
				t.Fatal(err)
			}
			if dst.Len() != src.Len() || b.paged.pages[dst.slot][metalKVSeedPages-1] != metalKVSeedPages {
				t.Fatal("follower did not get a private tail in the next slab")
			}
			want := readPagedLogits(t, b, src, 53)
			if got := readPagedLogits(t, b, dst, 53); !slices.Equal(got, want) {
				t.Fatal("cross-slab copy changed logits")
			}
		})
	}
}

// Exercise the short first-page splits with private continuations
// crossing a second page. The shared prefix ends before any branch ID.
func TestQwen3ShortHeaderForks(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN3_Q4_K")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_QWEN3_Q4_K")
	}
	b := openDenseReplayBatch(t, path, 8, 512)
	if !b.qwen3PromptPeers() || b.model.d != 4096 {
		t.Skip("requires Qwen3-8B Q4_K_M")
	}
	for shared := 8; shared <= 16; shared++ {
		prompts := make([][]int, 8)
		for i := range prompts {
			prompt := make([]int, shared+32+i)
			for j := range prompt {
				prompt[j] = 1000 + shared*300 + 17*j
				if j >= shared {
					prompt[j] += 10000 + i*100
				}
			}
			prompts[i] = prompt
		}
		checkDensePageFork(t, b, shared, prompts)
	}
}
