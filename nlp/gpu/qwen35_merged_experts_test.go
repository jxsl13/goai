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
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
)

type mergedPassProbe struct {
	*batchedMetalDecoder
	rows []int
}

func (d *mergedPassProbe) prefillMergedExperts(seq gpudecode.BatchSequence, prompt []int32, chunk int, prefix []int) error {
	d.rows = append(d.rows, len(prompt))
	return d.batchedMetalDecoder.prefillMergedExperts(seq, prompt, chunk, prefix)
}

func TestMergedExpertPrefillMatchesChunks(t *testing.T) {
	t.Run("resident", func(t *testing.T) { testMergedExpertPrefill(t, 0) })
	t.Run("streamed", func(t *testing.T) { testMergedExpertPrefill(t, 9) })
}

func testMergedExpertPrefill(t *testing.T, slots int) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	const ctxSize, chunk = 1200, 128
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	raw.Metadata["qwen35moe.context_length"] = uint32(ctxSize)
	open := func(merge int) (*BatchScheduler, *mergedPassProbe) {
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, ctxSize, WithMetalKVPoolTokens(2*ctxSize), WithMetalExpertStream(slots))
		if err != nil {
			t.Fatal(err)
		}
		probe := &mergedPassProbe{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
		s, err := NewBatchScheduler(probe, BatchSchedulerConfig{PrefillBatch: chunk, MergedPrefill: merge, ReusePrompt: true, CheckpointInterval: 512})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		t.Cleanup(s.Close)
		return s, probe
	}
	plain, none := open(0)
	merged, probe := open(4 * chunk)
	run := func(s *BatchScheduler, prompt []int) ([]float64, []int) {
		t.Helper()
		sampler := new(prefixProbeSampler)
		ctx := context.Background()
		stream, err := s.Submit(ctx, BatchRequest{Prompt: prompt, MaxNew: 4, Sampler: sampler})
		if err != nil {
			t.Fatal(err)
		}
		var out []int
		for {
			token, err := stream.Next(ctx)
			if err == io.EOF {
				return sampler.logits, append(out, stream.CachedPromptTokens())
			}
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, token)
		}
	}
	prompt := make([]int, 1100)
	for i := range prompt {
		prompt[i] = 7 + (i*i+3*i)%37
	}
	cached := 0
	for i, n := range []int{257, 385, 641, 700, 1100} {
		// Diverge halfway from the first text to restore a checkpoint.
		first := append([]int{40 + i}, prompt[1:n]...)
		second := slices.Clone(first)
		for j := n / 2; j < n; j++ {
			second[j] = 7 + (j*5+i)%37
		}
		for _, text := range [][]int{first, second} {
			wantLogits, want := run(plain, text)
			logits, got := run(merged, text)
			if !slices.Equal(got, want) || !slices.Equal(logits, wantLogits) {
				t.Fatalf("%d tokens: merged prefill changed the output or cache hit: %v, want %v", n, got, want)
			}
			cached += got[len(got)-1]
		}
	}
	if len(none.rows) != 0 || !slices.Contains(probe.rows, 4*chunk) || !slices.Contains(probe.rows, 2*chunk) || cached == 0 {
		t.Fatalf("merged passes %v, without merging %v, %d cached tokens", probe.rows, none.rows, cached)
	}
}

func TestMergedExpertPrefillRejectsPartialChunks(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	for _, paged := range []bool{false, true} {
		var options []MetalBatchOption
		if paged {
			options = append(options, WithMetalKVPoolTokens(128))
		}
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 64, options...)
		if err != nil {
			t.Fatal(err)
		}
		b := dec.(*batchedMetalDecoder)
		seq := b.NewSequence()
		if got := b.canMergeExperts(seq, 32); got != paged {
			t.Errorf("paged=%v: canMergeExperts = %v", paged, got)
		}
		// Separate chunks this small would not use grouped expert products.
		if b.canMergeExperts(seq, 31) {
			t.Error("merged chunks of 31 rows")
		}
		experts := b.model.nExperts
		b.model.nExperts = 32*b.model.topK/groupedExpertLoad + 1
		if b.canMergeExperts(seq, 32) {
			t.Errorf("merged chunks of 32 rows with %d experts", b.model.nExperts)
		}
		b.model.nExperts = experts
		if paged {
			for _, rows := range []int{0, 12, 72} {
				if err := b.prefillMergedExperts(seq, make([]int32, rows), 8, nil); err == nil {
					t.Errorf("accepted %d rows", rows)
				}
			}
			if err := b.prefillMergedExperts(seq, []int32{1, 2, 3, int32(b.model.v)}, 2, nil); err == nil {
				t.Error("accepted a token outside the vocabulary")
			}
			for _, header := range []int{0, 32, 33, 64, 96} {
				if err := b.prefillMergedExperts(seq, make([]int32, 64), 32, make([]int, header)); err == nil {
					t.Errorf("accepted merged checkpoint at %d", header)
				}
			}
			if seq.Len() != 0 {
				t.Errorf("rejected prompts advanced the sequence to %d", seq.Len())
			}
		}
		seq.Release()
		dec.Close()
	}
}

func openMLX4ExpertBatch(t *testing.T, slots int) *batchedMetalDecoder {
	t.Helper()
	path := os.Getenv("GOAI_TEST_MLX_QWEN36_35B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN36_35B")
	}
	return openQwen35MLXBatch(t, path, slots)
}

func openQwen35MLXBatch(t *testing.T, path string, slots int) *batchedMetalDecoder {
	t.Helper()
	ck, err := mlx.Open(path, mlx.WithTensorFilter(func(name string) bool {
		return !strings.Contains(name, "vision") && !strings.Contains(name, "visual")
	}))
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors, err := nlp.Qwen35GGUFFromMLX(ck)
	if err != nil {
		t.Fatal(err)
	}
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Version: 3, Metadata: meta, Tensors: tensors}}
	t.Cleanup(func() { raw.Close() })
	dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, 2048, WithMetalKVPoolTokens(slots*2048))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(dec.Close)
	return dec.(*batchedMetalDecoder)
}

// Compare both sides of the short FP32 projection boundary using the
// checkpoint whose expert groups and dense projections enable this path.
func TestMLX4MergedExpertTail(t *testing.T) {
	b := openMLX4ExpertBatch(t, 1)
	run := func(prompt []int32, chunk int, merged bool) []float32 {
		t.Helper()
		seq := b.NewSequence()
		defer seq.Release()
		active := []gpudecode.BatchSequence{seq}
		if merged {
			tail := len(prompt) % chunk
			if !b.canMergeExperts(seq, chunk) || !b.canMergeExpertTail(len(prompt)-tail, chunk, tail) {
				t.Fatal("merged tail unavailable")
			}
			if err := b.prefillMergedExperts(seq, prompt, chunk, nil); err != nil {
				t.Fatal(err)
			}
		} else {
			for part := range slices.Chunk(prompt, chunk) {
				if err := b.prefillBatchCache(active, [][]int32{part}); err != nil {
					t.Fatal(err)
				}
			}
		}
		if seq.Len() != len(prompt) {
			t.Fatalf("cached %d rows, want %d", seq.Len(), len(prompt))
		}
		var result []float32
		for _, id := range []int32{271, 16} {
			logits, err := b.Logits(active, []int32{id})
			if err != nil {
				t.Fatal(err)
			}
			row := make([]float32, logits.Cols())
			err = logits.DownloadF32(row)
			logits.Free()
			if err != nil {
				t.Fatal(err)
			}
			result = append(result, row...)
		}
		return result
	}
	prompt := make([]int32, 1536)
	for i := range prompt {
		prompt[i] = int32(100 + (17*i+i*i)%8191)
	}
	for _, tc := range []struct {
		chunk   int
		lengths []int
	}{
		{256, []int{288, 384, 511, 544, 831, 1152, 1279}},
		{512, []int{544, 767, 768, 1023, 1152}},
	} {
		for _, n := range tc.lengths {
			want := run(prompt[:n], tc.chunk, false)
			got := run(prompt[:n], tc.chunk, true)
			if !slices.Equal(got, want) {
				t.Errorf("merging %d rows in chunks of %d changed continuation logits", n, tc.chunk)
			}
		}
	}
}

// Keep slot zero occupied so a bad state offset cannot hide behind it.
// Capturing a checkpoint must preserve the cold logits exactly. A restored
// suffix uses narrower projections, so compare its distribution separately.
func TestMLX4SharedScan(t *testing.T) {
	b := openMLX4ExpertBatch(t, 2)
	held := b.NewSequence()
	defer held.Release()
	for _, tail := range []int{1, 2, 7, 23, 24, 31, 32, 33, 64, 127, 128, 192, 255, 256} {
		checkMLX4SharedScan(t, b, 256, tail)
	}
	for _, tc := range [][2]int{{288, 33}, {320, 49}, {352, 61}, {384, 32}, {416, 63}, {448, 44}, {448, 64}} {
		checkMLX4SharedScan(t, b, tc[0], tc[1])
	}
}

func checkMLX4SharedScan(t *testing.T, b *batchedMetalDecoder, header, tail int) {
	t.Helper()
	const chunk = 256
	prompt := make([]int, header+tail+1)
	tokens := make([]int32, len(prompt))
	for i := range prompt {
		prompt[i] = 100 + (17*i+i*i+tail+9*(header-chunk))%8191
		tokens[i] = int32(prompt[i])
	}
	run := func(seq gpudecode.BatchSequence, prefix []int) []float32 {
		t.Helper()
		defer seq.Release()
		a := []gpudecode.BatchSequence{seq}
		rows := tokens[seq.Len() : len(tokens)-1]
		switch {
		case header == chunk:
			if _, _, err := b.prefill(a, [][]int32{rows}, prefillCache, prefix); err != nil {
				t.Fatal(err)
			}
		case prefix != nil:
			if err := b.prefillMergedExperts(seq, rows, chunk, prefix); err != nil {
				t.Fatal(err)
			}
		default:
			for part := range slices.Chunk(rows, chunk) {
				if err := b.prefillBatchCache(a, [][]int32{part}); err != nil {
					t.Fatal(err)
				}
			}
		}
		logits, err := b.Logits(a, tokens[len(tokens)-1:])
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		row := make([]float32, logits.Cols())
		if err := logits.DownloadF32(row); err != nil {
			t.Fatal(err)
		}
		return row
	}
	want := run(b.NewSequence(), nil)
	got := run(b.NewSequenceForPrompt(prompt), prompt[:header])
	if !slices.Equal(got, want) {
		t.Errorf("tail %d changed cold logits", tail)
	}
	seq := b.NewSequenceForPrompt(prompt)
	if seq.Len() != header {
		t.Fatalf("tail %d cached %d", tail, seq.Len())
	}
	warm := run(seq, nil)
	checkMLX4Distribution(t, warm, want, header, tail)
}

func checkMLX4Distribution(t *testing.T, warm, want []float32, header, tail int) {
	t.Helper()
	top, ref := slices.Max(warm), slices.Max(want)
	var dot, xx, yy, a, c float64
	for i, v := range warm {
		x, y := float64(v), float64(want[i])
		dot += x * y
		xx += x * x
		yy += y * y
		a += math.Exp(x - float64(top))
		c += math.Exp(y - float64(ref))
	}
	var tv float64
	for i, v := range warm {
		tv += math.Abs(math.Exp(float64(v)-float64(top))/a-math.Exp(float64(want[i])-float64(ref))/c) * 0.5
	}
	cosine := dot / math.Sqrt(xx*yy)
	t.Logf("header %d tail %d cosine %.8f TV %.6f", header, tail, cosine, tv)
	if !(cosine >= 0.995 && tv <= 0.10) || slices.Index(warm, top) != slices.Index(want, ref) {
		t.Errorf("tail %d changed the continuation distribution or greedy token", tail)
	}
}

// A second header can branch after the first chunk but before the
// checkpoint in the second chunk. The two states must remain independent.
func TestMergedHeaderFork(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	raw := batchPrefixFixture(t, "qwen35moe", 256)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 3, 256, WithMetalKVPoolTokens(768))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	checkMergedHeaderFork(t, dec.(*batchedMetalDecoder), 64, 96)
}

func TestMLX4MergedHeaderFork(t *testing.T) {
	checkMergedHeaderFork(t, openMLX4ExpertBatch(t, 3), 256, 352)
}

func checkMergedHeaderFork(t *testing.T, b *batchedMetalDecoder, chunk, header int) {
	t.Helper()
	held := b.NewSequence()
	defer held.Release()
	ids := make([]int, 2*chunk+1)
	tokens := make([]int32, len(ids))
	for i := range ids {
		ids[i] = 1 + (i*i+17*i)%37
		tokens[i] = int32(ids[i])
	}
	leader := b.NewSequenceForPrompt(ids)
	if err := b.prefillMergedExperts(leader, tokens[:2*chunk], chunk, ids[:header]); err != nil {
		t.Fatal(err)
	}
	if b.paged.states.Len() != 1 || int64(b.checkpointBytes) != b.snapshotBytes() {
		t.Fatal("expected one allocated checkpoint")
	}
	branch := slices.Clone(ids)
	branch[chunk]++
	fork := b.NewSequenceForPrompt(branch)
	if fork == nil {
		t.Fatal("parked checkpoint consumed the last slot")
	}
	if fork.Len() != chunk {
		t.Fatalf("restored %d rows, want %d", fork.Len(), chunk)
	}
	tokens[chunk]++
	suffix := [][]int32{tokens[chunk : 2*chunk]}
	if _, _, err := b.prefill([]gpudecode.BatchSequence{fork}, suffix, prefillCache, branch[:header]); err != nil {
		t.Fatal(err)
	}
	got := readPagedLogits(t, b, fork, tokens[2*chunk])
	fork.Release()
	leader.Release()
	old := b.NewSequenceForPrompt(ids)
	if old.Len() != header {
		t.Fatalf("lost longer header, restored %d", old.Len())
	}
	old.Release()
	other := b.NewSequenceForPrompt(branch)
	if other.Len() != header {
		t.Fatalf("new branch restored %d rows, want %d", other.Len(), header)
	}
	other.Release()
	cold := b.NewSequence()
	defer cold.Release()
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{cold}, [][]int32{tokens[:chunk]}); err != nil {
		t.Fatal(err)
	}
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{cold}, suffix); err != nil {
		t.Fatal(err)
	}
	want := readPagedLogits(t, b, cold, tokens[2*chunk])
	if !slices.Equal(got, want) {
		t.Fatal("parked first chunk changed continuation logits")
	}
}

func TestMetalEvictedSharedHeader(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	for _, arch := range []string{"qwen35", "qwen35moe"} {
		t.Run(arch, func(t *testing.T) {
			raw := batchPrefixFixture(t, arch, 1536)
			dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 1536, WithMetalKVPoolTokens(3072))
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			checkEvictedHeader(t, dec.(*batchedMetalDecoder), arch == "qwen35")
		})
	}
}

func TestDenseMLXSharedHeader(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires GOAI_TEST_MLX_QWEN35_9B and paged Metal KV")
	}
	b := openQwen35MLXBatch(t, path, 2)
	if !b.model.denseQwen35() {
		t.Fatal("expected dense Qwen3.5")
	}
	checkEvictedHeader(t, b, true)
	held := b.NewSequence()
	defer held.Release()
	for _, tail := range []int{1, 7, 23, 31, 32, 33, 64, 127, 128, 255, 256} {
		checkMLX4SharedScan(t, b, 256, tail)
	}
}

func TestMLX4EvictedSharedHeader(t *testing.T) {
	checkEvictedHeader(t, openMLX4ExpertBatch(t, 2), true)
}

// Force reuse while the original slot is still active. The idle slot
// must hold an independent copy after the snapshot buffer is released.
func checkEvictedHeader(t *testing.T, b *batchedMetalDecoder, forceEviction bool) {
	t.Helper()
	if b.model.denseQwen35() {
		checkEvictedHeaderRows(t, b, forceEviction, 256)
	}
	for _, header := range []int{352, 512, 1024} {
		checkEvictedHeaderRows(t, b, forceEviction, header)
	}
}

func checkEvictedHeaderRows(t *testing.T, b *batchedMetalDecoder, forceEviction bool, header int) {
	t.Helper()
	ids := make([]int, header+1)
	input := make([]int32, header)
	for i := range input {
		ids[i] = 1 + (i+header)%37
		input[i] = int32(ids[i])
	}
	ids[header] = 17
	leader := b.NewSequenceForPrompt(ids).(*metalBatchSequence)
	defer leader.Release()
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{leader}, [][]int32{input}); err != nil {
		t.Fatal(err)
	}
	leader.rememberBlockPrefix(ids[:header], sharedCheckpoint)
	want := readPagedLogits(t, b, leader, 17)
	if b.paged.states.Len() != 1 {
		t.Fatal("missing initial shared checkpoint")
	}
	refs := slices.Clone(b.paged.refs)
	used := b.checkpointBytes
	var state growBuffer
	if forceEviction {
		b.checkpointBytes = metalPrefixCheckpointBytes
		state = b.allocatePrefixState()
		b.checkpointBytes = used
	} else {
		// The small routed fixture has no MLX4 bank. Exercise the transfer directly.
		entry := b.paged.states.Front().Value.(*metalCachedPage)
		if !b.parkSharedHeader(entry) {
			t.Fatal("failed to park shared header")
		}
		state = b.paged.takeCheckpoint(entry)
	}
	if state.b == nil || state.n*4 != used || b.paged.states.Len() != 0 || !slices.Equal(refs, b.paged.refs) {
		t.Fatal("transfer allocated storage or changed KV ownership")
	}
	b.releasePrefixState(state)
	next := b.NewSequenceForPrompt(ids)
	if next == nil {
		t.Fatal("parked state consumed the last slot")
	}
	defer next.Release()
	if next.Len() != header {
		t.Fatalf("restored %d rows, want %d", next.Len(), header)
	}
	if got := readPagedLogits(t, b, next, 17); !slices.Equal(got, want) {
		t.Fatalf("restored %d-token header changed logits", header)
	}
}

func TestDenseMLXShortPrompt(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN35_9B")
	}
	checkQwen35ShortPrompt(t, openQwen35MLXBatch(t, path, 2), 2, 64)
}

func TestDenseIQ4XSShortPrompt(t *testing.T) {
	path := os.Getenv("GOAI_TEST_IQ4_XS_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_IQ4_XS_QWEN35_9B")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 2048, WithMetalKVPoolTokens(4096))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	checkQwen35ShortPrompt(t, dec.(*batchedMetalDecoder), 2, 64)
}

func TestRoutedMLXShortPrompt(t *testing.T) {
	checkQwen35ShortPrompt(t, openMLX4ExpertBatch(t, 2), 8, 31)
}

// Compare an ordinary prefill followed by a separate sampling row with
// scoring the prompt in one pass. Repeat using the saved state immediately
// before the last prompt token to exercise the replay boundary.
func checkQwen35ShortPrompt(t *testing.T, b *batchedMetalDecoder, first, limit int) {
	t.Helper()
	if b.sampleRowLimit != limit {
		t.Fatalf("got %d sampling rows", b.sampleRowLimit)
	}
	if b.predictPrompt(limit+1, 0, false) || b.predictPrompt(limit+1, 31, false) || b.predictPrompt(limit, 0, true) {
		t.Fatal("combined scoring outside the prompt range")
	}
	held := b.NewSequence()
	defer held.Release()
	for n := 2; n <= limit; n++ {
		if b.predictPrompt(n, 0, false) != (n >= first) || b.predictPrompt(n, 31, false) != (n >= first) {
			t.Fatalf("wrong sampling policy for %d rows", n)
		}
		if n < first {
			continue
		}
		checkQwen35PromptReplay(t, b, 0, n)
		checkQwen35PromptReplay(t, b, 31, n)
	}
}

func checkQwen35PromptReplay(t *testing.T, b *batchedMetalDecoder, pos, rows int) {
	t.Helper()
	prompt := make([]int, pos+rows)
	tokens := make([]int32, len(prompt))
	n := len(prompt)
	for i := range prompt {
		prompt[i] = 1000 + 17*i + n + 100*pos
		tokens[i] = int32(prompt[i])
	}
	start := func() *metalBatchSequence {
		seq := b.NewSequence().(*metalBatchSequence)
		if pos > 0 {
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[:pos]}); err != nil {
				t.Fatal(err)
			}
		}
		return seq
	}
	cold := start()
	if err := b.prefillBatchCache([]gpudecode.BatchSequence{cold}, [][]int32{tokens[pos : n-1]}); err != nil {
		t.Fatal(err)
	}
	want := readPagedLogits(t, b, cold, tokens[n-1])
	cold.Release()
	if pos > 0 {
		seed := start()
		seed.RememberConsumed(prompt[:pos])
		seed.Release()
	}
	seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
	if seq.Len() != pos {
		t.Fatalf("restored %d rows before scoring, want %d", seq.Len(), pos)
	}
	_, scores, err := b.prefill([]gpudecode.BatchSequence{seq}, [][]int32{tokens[pos:]}, prefillScores, prompt[:n-1])
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, scores.Cols())
	if err := scores.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	scores.Free()
	checkMLX4Distribution(t, got, want, n-1, 1)
	seq.RememberConsumed(prompt)
	seq.Release()
	replay := b.NewSequenceForPrompt(prompt)
	if replay.Len() != n-1 {
		t.Fatalf("%d tokens restored %d rows", n, replay.Len())
	}
	checkMLX4Distribution(t, readPagedLogits(t, b, replay, tokens[n-1]), want, n-1, 1)
	replay.Release()
}

// Eight live prompts compete for five snapshots. Check the three
// extra states after the original requests have decoded past them.
func TestDenseMLXIdleReplays(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN35_9B")
	}
	const clients = 8
	groups := make([][]int32, clients)
	prompts := make([][]int, clients)
	replays := make([][]int, clients)
	for i := range clients {
		for j := range 8 {
			id := 1000 + i*10 + j
			prompts[i] = append(prompts[i], id)
			groups[i] = append(groups[i], int32(id))
		}
		replays[i] = prompts[i][:7]
	}
	for _, first := range []int{clients, 5} {
		t.Run(fmt.Sprintf("first-%d", first), func(t *testing.T) {
			b := openQwen35MLXBatch(t, path, 16)
			b.slotSimilarity = new(float32(.1))
			checkDenseMLXReplayBatches(t, b, prompts, groups, replays, first)
		})
	}
}

func checkDenseMLXReplayBatches(t *testing.T, b *batchedMetalDecoder, prompts [][]int, groups [][]int32, replays [][]int, first int) {
	t.Helper()
	var want []float32
	var width int
	for start := 0; start < len(groups); start += first {
		end := min(start+first, len(groups))
		active := make([]gpudecode.BatchSequence, end-start)
		for i := range active {
			active[i] = b.NewSequenceForPrompt(prompts[start+i])
		}
		rows := groups[start:end]
		if start > 0 {
			// Earlier clients own all five buffers. Advance the other
			// requests before jointly scoring their two remaining rows.
			seeds := make([][]int32, len(rows))
			suffix := make([][]int32, len(rows))
			for i, row := range rows {
				seeds[i], suffix[i] = row[:6], row[6:]
			}
			if err := b.prefillBatchCache(active, seeds); err != nil {
				t.Fatal(err)
			}
			rows = suffix
		}
		_, scores, err := b.selectedStep(active, rows, 0, false, replays[start:end])
		if err != nil {
			t.Fatal(err)
		}
		width = scores.Cols()
		data := make([]float32, width*len(active))
		err = scores.DownloadF32(data)
		scores.Free()
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, data...)
		for i, seq := range active {
			seq.(*metalBatchSequence).RememberConsumed(prompts[start+i])
			seq.Release()
		}
		if start > 0 {
			for i := range first {
				if !slices.Equal(b.prefixes[i].prompt, replays[i]) {
					t.Fatalf("evicted earlier prompt %d", i)
				}
			}
		}
	}
	if b.checkpointBytes != 5*int(b.snapshotBytes()) {
		t.Fatalf("allocated %d snapshot bytes", b.checkpointBytes)
	}
	for i, prompt := range prompts {
		seq := b.NewSequenceForPrompt(append(slices.Clone(prompt), 1200))
		if seq.Len() != len(prompt) {
			t.Fatalf("slot %d lost the live continuation", i)
		}
		seq.(*metalBatchSequence).RememberConsumed(prompt)
		seq.Release()
	}
	for i, prompt := range prompts {
		seq := b.NewSequenceForPrompt(prompt)
		if seq.Len() != 7 {
			t.Fatalf("slot %d restored %d rows", i, seq.Len())
		}
		got := readPagedLogits(t, b, seq, groups[i][7])
		checkMLX4Distribution(t, got, want[i*width:][:width], 7, 1)
		seq.Release()
	}
}

// Six clients fill four snapshot buffers and two spare recurrent slots.
// Compare complete score vectors in the same row order before and after replay.
func TestRoutedMLXIdleReplays(t *testing.T) {
	b := openMLX4ExpertBatch(t, 8)
	b.slotSimilarity = new(float32(.1))
	// Leave full-page snapshots resident before the longer replay.
	for _, length := range []int{64, 257, 512} {
		t.Run(fmt.Sprint(length), func(t *testing.T) {
			checkRoutedReplays(t, b, length, 6, 4)
		})
	}
}

func TestPlannedMLXReplays(t *testing.T) {
	b := openMLX4ExpertBatch(t, 8)
	b.slotSimilarity = new(float32(.1))
	b.SetPromptReplayBudget(8 * b.snapshotBytes())
	checkRoutedReplays(t, b, 320, 8, 8)
}

func checkRoutedReplays(t *testing.T, b *batchedMetalDecoder, length, clients, snapshots int) {
	t.Helper()
	prompts := make([][]int, clients)
	prefixes := make([][]int32, clients)
	active := make([]gpudecode.BatchSequence, clients)
	last := make([]int32, clients)
	for i := range clients {
		for j := range length {
			id := 1000 + 10*length + 100*i + j
			prompts[i] = append(prompts[i], id)
			if j < length-1 {
				prefixes[i] = append(prefixes[i], int32(id))
			} else {
				last[i] = int32(id)
			}
		}
		active[i] = b.NewSequenceForPrompt(prompts[i])
		if active[i].Len() != 0 {
			t.Fatal("unexpected prefix hit")
		}
	}
	if err := b.prefillBatchCache(active, prefixes); err != nil {
		t.Fatal(err)
	}
	for i, seq := range active {
		seq.(*metalBatchSequence).RememberPrompt(prompts[i][:length-1])
	}
	score := func() []float32 {
		t.Helper()
		logits, err := b.Logits(active, last)
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		data := make([]float32, clients*logits.Cols())
		if err := logits.DownloadF32(data); err != nil {
			t.Fatal(err)
		}
		return data
	}
	want := score()
	for i, seq := range active {
		seq.(*metalBatchSequence).RememberConsumed(prompts[i])
		seq.Release()
	}
	if b.checkpointBytes != snapshots*int(b.snapshotBytes()) {
		t.Fatalf("allocated %d snapshot bytes", b.checkpointBytes)
	}
	for i, prompt := range prompts {
		seq := b.NewSequenceForPrompt(prompt)
		if seq.Len() != length-1 {
			t.Fatalf("request %d restored %d rows", i, seq.Len())
		}
		active[i] = seq
		defer seq.Release()
	}
	if got := score(); !slices.Equal(got, want) {
		t.Fatal("routed replay changed logits")
	}
}

// Grow the KV pool between prompt and decode and compare every score
// with a second pass that starts with the entire pool committed.
func TestMLXReplayReturnsKVSpace(t *testing.T) {
	checkReplayReturnsKVSpace(t, openMLX4ExpertBatch(t, 8), 4)
}

func TestDenseMLXReplayReturnsKVSpace(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN35_9B")
	}
	b := openQwen35MLXBatch(t, path, 16)
	checkReplayReturnsKVSpace(t, b, 5)
}

func checkReplayReturnsKVSpace(t *testing.T, b *batchedMetalDecoder, retained int64, stops ...checkpointKind) {
	t.Helper()
	clients := len(b.slots)
	size := b.snapshotBytes()
	total := int64(clients*(1+len(stops))) * size
	b.ConfigurePromptReplays(total, true)
	prompts := make([][]int, clients)
	inputs := make([][]int32, clients)
	last := make([]int32, clients)
	for i := range clients {
		for j := range max(63, 32*len(stops)+31) {
			id := 1000 + 100*i + j
			prompts[i] = append(prompts[i], id)
			inputs[i] = append(inputs[i], int32(id))
		}
		last[i] = int32(1100 + i)
	}
	run := func(grow bool) []float32 {
		t.Helper()
		active := make([]gpudecode.BatchSequence, clients)
		for i := range active {
			active[i] = b.NewSequenceForPrompt(append(slices.Clone(prompts[i]), int(last[i])))
			if active[i].Len() != 0 {
				t.Fatal("unexpected hit")
			}
			defer active[i].Release()
		}
		rows := make([][]int32, clients)
		for k := 0; k <= len(stops); k++ {
			end := len(inputs[0])
			if k < len(stops) {
				end = (k + 1) * 32
			}
			for i, input := range inputs {
				rows[i] = input[k*32 : end]
			}
			if err := b.prefillBatchCache(active, rows); err != nil {
				t.Fatal(err)
			}
			if k < len(stops) {
				for i, seq := range active {
					seq.(*metalBatchSequence).rememberBlockPrefix(prompts[i][:end], stops[k])
				}
			}
		}
		for i, seq := range active {
			seq.(*metalBatchSequence).RememberPrompt(prompts[i])
		}
		p := b.paged
		if grow {
			if int64(b.checkpointBytes) != total {
				t.Fatalf("before growth: %d bytes", b.checkpointBytes)
			}
			used := len(p.refs) - len(p.free)
			if err := b.preparePagedSpace(p.layout.pages - used); err != nil {
				t.Fatal(err)
			}
		}
		if len(p.refs) != p.layout.pages || int64(b.checkpointBytes) != retained*size {
			t.Fatalf("committed %d/%d pages with %d replay bytes", len(p.refs), p.layout.pages, b.checkpointBytes)
		}
		logits, err := b.Logits(active, last)
		if err != nil {
			t.Fatal(err)
		}
		defer logits.Free()
		out := make([]float32, clients*logits.Cols())
		if err := logits.DownloadF32(out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	got := run(true)
	// Start the control with the same prompts but no saved page states.
	b.trimPromptCache(0)
	if want := run(false); !slices.Equal(got, want) {
		t.Fatal("KV growth changed live scores")
	}
}

// Compare both lanes with independent single-stream scans through a KV page change.
func TestDenseIQ4XSPairedDecode(t *testing.T) {
	path := os.Getenv("GOAI_TEST_IQ4_XS_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_IQ4_XS_QWEN35_9B")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 4, 2048, WithMetalKVPoolTokens(8192))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	b := dec.(*batchedMetalDecoder)
	pair := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence()}
	solo := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence()}
	for lane := range pair {
		defer pair[lane].Release()
		defer solo[lane].Release()
		prompt := make([]int32, 31+lane)
		for i := range prompt {
			prompt[i] = int32(500 + lane*100 + i)
		}
		for _, seq := range []gpudecode.BatchSequence{pair[lane], solo[lane]} {
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{prompt}); err != nil {
				t.Fatal(err)
			}
		}
	}
	for step := range 8 {
		tokens := []int32{int32(700 + step), int32(1000 + 17*step)}
		logits, err := b.Logits(pair, tokens)
		if err != nil {
			t.Fatal(err)
		}
		width := logits.Cols()
		data := make([]float32, 2*width)
		err = logits.DownloadF32(data)
		logits.Free()
		if err != nil {
			t.Fatal(err)
		}
		for i, seq := range solo {
			want := readPagedLogits(t, b, seq, tokens[i])
			checkMLX4Distribution(t, data[i*width:][:width], want, 31+i, step+1)
		}
	}
}

func openDenseQ4KReplayBatch(t *testing.T, slots, context int) *batchedMetalDecoder {
	t.Helper()
	path := os.Getenv("GOAI_TEST_Q4_K_QWEN35")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_Q4_K_QWEN35")
	}
	return openDenseReplayBatch(t, path, slots, context)
}

func openDenseReplayBatch(t testing.TB, path string, slots, context int) *batchedMetalDecoder {
	t.Helper()
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, context, WithMetalKVPoolTokens(slots*context))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(dec.Close)
	return dec.(*batchedMetalDecoder)
}

func TestDenseQ4KReplayReturnsKVSpace(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 16, 2048)
	slots := len(b.slots)
	size := b.snapshotBytes()
	if size <= metalPrefixCheckpointBytes/int64(slots) {
		t.Fatal("fixture cannot exercise borrowed storage")
	}
	checkReplayReturnsKVSpace(t, b, metalPrefixCheckpointBytes/size)
}

// Fill the slots one at a time, then require every replay at once.
// Move from private tails to shared pages without clearing the decoder.
func TestDenseQ4KStaggeredReplays(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 16, 2048)
	slots := len(b.slots)
	b.ConfigurePromptReplays(int64(slots)*b.snapshotBytes(), true)
	for _, n := range []int{63, 64} {
		prompts := make([][]int, slots)
		for i := range slots {
			tokens := make([]int32, n)
			for j := range tokens {
				tokens[j] = int32(2000*(n-62) + 100*i + j)
				prompts[i] = append(prompts[i], int(tokens[j]))
			}
			seq := b.NewSequenceForPrompt(prompts[i]).(*metalBatchSequence)
			if seq.Len() != 0 {
				t.Fatal("unexpected hit during serial fill")
			}
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens}); err != nil {
				t.Fatal(err)
			}
			seq.RememberPrompt(prompts[i])
			readPagedLogits(t, b, seq, 500)
			prompts[i] = append(prompts[i], 500)
			seq.RememberConsumed(prompts[i])
			seq.Release()
		}
		active := make([]gpudecode.BatchSequence, slots)
		for i, prompt := range prompts {
			seq := b.NewSequenceForPrompt(prompt)
			if seq.Len() != n {
				t.Fatalf("slot %d restored %d of %d", i, seq.Len(), n)
			}
			active[i] = seq
		}
		for i, seq := range active {
			seq.(*metalBatchSequence).RememberConsumed(prompts[i][:n])
			seq.Release()
		}
	}
}

func TestDenseQ4KTailsReturnKVSpace(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 16, 4096)
	checkReplayReturnsKVSpace(t, b, metalPrefixCheckpointBytes/b.snapshotBytes(), tailCheckpoint)
}

// Save three intermediate stops and a private tail per prompt. Two
// snapshots per slot suffice for the last full page and exact replay.
func TestDenseQ4KMultiChunkReplays(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 16, 4096)
	budget := 2 * int64(len(b.slots)) * b.snapshotBytes()
	b.ConfigurePromptReplays(budget, true)
	const end = 127
	prompts := make([][]int, len(b.slots))
	want := make([][]float32, len(b.slots))
	for i := range prompts {
		tokens := make([]int32, end)
		for j := range tokens {
			tokens[j] = int32(500 + 200*i + j)
			prompts[i] = append(prompts[i], int(tokens[j]))
		}
		prompts[i] = append(prompts[i], 100)
		seq := b.NewSequenceForPrompt(prompts[i]).(*metalBatchSequence)
		if seq.Len() != 0 {
			t.Fatal("unexpected hit during fill")
		}
		for pos := 0; pos < end; pos += 32 {
			next := min(pos+32, end)
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[pos:next]}); err != nil {
				t.Fatal(err)
			}
			if next < end {
				kind := tailCheckpoint
				if pos == 0 {
					kind = periodicCheckpoint
				}
				seq.rememberBlockPrefix(prompts[i][:next], kind)
			}
		}
		seq.RememberPrompt(prompts[i][:end])
		want[i] = readPagedLogits(t, b, seq, 100)
		seq.RememberConsumed(prompts[i])
		seq.Release()
	}
	if int64(b.checkpointBytes) > budget {
		t.Fatal("exceeded planned storage")
	}
	for i, prompt := range prompts {
		seq := b.NewSequenceForPrompt(prompt)
		defer seq.Release()
		if seq.Len() != end {
			t.Fatalf("prompt %d restored %d rows", i, seq.Len())
		}
		if !slices.Equal(readPagedLogits(t, b, seq, 100), want[i]) {
			t.Fatalf("prompt %d changed scores", i)
		}
	}
}

func TestDenseQ4KMidpointsReturnKVSpace(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 8, 8192)
	checkReplayReturnsKVSpace(t, b, metalPrefixCheckpointBytes/b.snapshotBytes(), midpointCheckpoint, tailCheckpoint)
}

func TestDenseQ4KPromptPeers(t *testing.T) {
	checkDensePromptPeers(t, openDenseQ4KReplayBatch(t, 16, 4096))
}

func TestDenseMLXPromptPeers(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN35_9B")
	}
	b := openQwen35MLXBatch(t, path, 16)
	if !b.mlx4PromptPeers {
		t.Fatal("MLX4 prompt collection disabled")
	}
	checkDensePromptPeers(t, b)
}

func TestDenseIQ4XSPromptPeers(t *testing.T) {
	path := os.Getenv("GOAI_TEST_IQ4_XS_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_IQ4_XS_QWEN35_9B")
	}
	b := openDenseReplayBatch(t, path, 16, 4096)
	if b.mlx4PromptPeers {
		t.Fatal("IQ4_XS used MLX4 prompt collection")
	}
	checkDensePromptPeers(t, b)
}

// Compare grouped prompt scores and each restored sampling row with
// independent prefill and decode on the same checkpoint.
func checkDensePromptPeers(t *testing.T, b *batchedMetalDecoder) {
	t.Helper()
	b.ConfigurePromptReplays(16*b.snapshotBytes(), true)
	wide := b.model.d == 2048
	wantRows := 112
	if wide {
		wantRows = 256
	}
	if peers, rows := b.densePeerLimits(16, 16); peers != 16 || rows != wantRows {
		t.Fatalf("peer limits %d/%d", peers, rows)
	}
	if b.sampleRowLimit != 64 {
		t.Fatalf("combined limit %d", b.sampleRowLimit)
	}
	cases := [][]int{
		{4, 6, 9, 12}, {8, 8, 8, 8}, {7, 8, 8, 10}, {16, 16, 16, 16},
		{32, 31, 2}, {48, 48}, {52, 60},
		slices.Repeat([]int{2, 4, 6}, 4), slices.Repeat([]int{2, 4, 6, 8}, 4), slices.Repeat([]int{7}, 16),
	}
	if wide {
		for _, n := range []int{8, 9, 10, 12, 14, 16} {
			cases = append(cases, slices.Repeat([]int{n}, 16))
		}
		cases = append(cases, slices.Repeat([]int{13}, 9), slices.Repeat([]int{8, 15, 12, 16}, 4))
	}
	// These larger batches share prefix work and
	// reserve the last token of each request for a separate step.
	separateFrom := len(cases)
	if b.mlx4PromptPeers {
		for n := 8; n <= 12; n++ {
			cases = append(cases, slices.Repeat([]int{n}, 16))
		}
		cases = append(cases, slices.Repeat([]int{12}, 12), slices.Repeat([]int{8, 9, 10, 12}, 4))
		for n := 13; n <= 32; n++ {
			cases = append(cases, slices.Repeat([]int{n}, 16))
		}
		cases = append(cases, slices.Repeat([]int{16}, 9), slices.Repeat([]int{13, 17, 24, 32}, 4))
	}
	if b.mlx4PromptPeers || b.shortPrefillTile == 64 {
		for n := 33; n <= 64; n++ {
			cases = append(cases, slices.Repeat([]int{n}, 8))
		}
		for _, n := range []int{33, 40, 48, 56, 57, 64} {
			cases = append(cases, slices.Repeat([]int{n}, 4))
		}
		cases = append(cases, []int{33, 64, 34, 63, 40, 48, 56, 57}, []int{63, 64})
	}
	if (b.mlx4PromptPeers || b.shortPrefillTile == 64) && b.densePromptLimit() > 64 {
		for n := 65; n <= 128; n++ {
			cases = append(cases, slices.Repeat([]int{n}, 4))
		}
		for _, n := range []int{65, 72, 80, 96, 112, 128} {
			cases = append(cases, []int{n, n})
		}
		cases = append(cases, []int{65, 128, 96, 112}, slices.Repeat([]int{65}, 7), slices.Repeat([]int{80}, 6), slices.Repeat([]int{96}, 5))
	}
	checkDensePromptGroups(t, b, cases, separateFrom)
}

// Check the two-pass admission window at a full first tile, with
// a single remaining row per stream, and at the longest eligible prefix.
func TestDenseMLXThroughputPeers(t *testing.T) {
	path := os.Getenv("GOAI_TEST_MLX_QWEN35_9B")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		t.Skip("requires M2 Pro and GOAI_TEST_MLX_QWEN35_9B")
	}
	b := openQwen35MLXBatch(t, path, 16)
	b.ConfigurePromptReplays(16*b.snapshotBytes(), true)
	cases := [][]int{slices.Repeat([]int{65}, 16)}
	for _, n := range []int{66, 72, 80, 96, 112, 128} {
		cases = append(cases, slices.Repeat([]int{n}, 8))
	}
	checkDensePromptGroups(t, b, cases, 0)
}

// Compare complete groups and the seven remaining streams after a
// solo first response, including an uneven first tile.
func TestDenseQ4KBurstProfiles(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 16, 4096)
	if b.firstResponseLimit() != 96 {
		t.Fatal("mapped Q4_K burst profiles unavailable")
	}
	b.ConfigurePromptReplays(16*b.snapshotBytes(), true)
	cases := [][]int{slices.Repeat([]int{65}, 16)}
	for _, n := range []int{65, 80, 96} {
		for _, k := range []int{7, 8} {
			cases = append(cases, slices.Repeat([]int{n}, k))
		}
	}
	checkDensePromptGroups(t, b, cases, 0)
}

func checkDensePromptGroups(t *testing.T, b *batchedMetalDecoder, cases [][]int, separateFrom int) {
	t.Helper()
	for round, lengths := range cases {
		var groups [][]int32
		var prompts, replays [][]int
		var want [][]float32
		for i, n := range lengths {
			tokens := make([]int32, n)
			prompt := make([]int, n)
			for j := range n {
				prompt[j] = (1000 + round*2000 + i*100 + j) % b.model.v
				tokens[j] = int32(prompt[j])
			}
			seq := b.NewSequence()
			if err := b.prefillBatchCache([]gpudecode.BatchSequence{seq}, [][]int32{tokens[:n-1]}); err != nil {
				t.Fatal(err)
			}
			want = append(want, readPagedLogits(t, b, seq, tokens[n-1]))
			seq.Release()
			groups = append(groups, tokens)
			prompts = append(prompts, prompt)
			replays = append(replays, prompt[:n-1])
		}
		active := make([]gpudecode.BatchSequence, len(prompts))
		for i, prompt := range prompts {
			active[i] = b.NewSequenceForPrompt(prompt)
			if active[i].Len() != 0 {
				t.Fatal("unexpected hit on cold prompt")
			}
		}
		var data []float32
		if round >= separateFrom {
			last := make([]int32, len(groups))
			for i, g := range groups {
				last[i] = g[len(g)-1]
				groups[i] = g[:len(g)-1]
			}
			// Spread a full tile over equal-length prefixes. The
			// earliest groups receive any remainder rows.
			rows := 0
			for _, g := range groups {
				rows += len(g)
			}
			if rows > metalBatchTile {
				first := make([][]int32, len(groups))
				for i, g := range groups {
					split := metalBatchTile / len(groups)
					if i < metalBatchTile%len(groups) {
						split++
					}
					first[i], groups[i] = g[:split], g[split:]
				}
				if err := b.prefillBatchCache(active, first); err != nil {
					t.Fatal(err)
				}
			}
			if err := b.prefillBatchCache(active, groups); err != nil {
				t.Fatal(err)
			}
			for i, seq := range active {
				seq.(*metalBatchSequence).RememberPrompt(replays[i])
			}
			data = batchLogits(t, b, active, last)
		} else {
			_, scores, err := b.selectedStep(active, groups, 0, false, replays)
			if err != nil {
				t.Fatal(err)
			}
			data = make([]float32, len(active)*scores.Cols())
			err = scores.DownloadF32(data)
			scores.Free()
			if err != nil {
				t.Fatal(err)
			}
		}
		width := len(data) / len(active)
		for i, seq := range active {
			checkMLX4Distribution(t, data[i*width:][:width], want[i], round, i)
			seq.(*metalBatchSequence).RememberConsumed(prompts[i])
			seq.Release()
		}
		for i, prompt := range prompts {
			seq := b.NewSequenceForPrompt(prompt)
			if seq.Len() != len(prompt)-1 {
				t.Fatalf("prompt %d restored %d rows", i, seq.Len())
			}
			checkMLX4Distribution(t, readPagedLogits(t, b, seq, int32(prompt[len(prompt)-1])), want[i], round, i)
			seq.Release()
		}
	}
}

func TestDenseQ4KShortPrompt(t *testing.T) {
	b := openDenseQ4KReplayBatch(t, 2, 2048)
	held := b.NewSequence()
	defer held.Release()
	for rows := 2; rows <= 64; rows++ {
		if !b.predictPrompt(rows, 0, false) {
			continue
		}
		checkQwen35PromptReplay(t, b, 0, rows)
		checkQwen35PromptReplay(t, b, 31, rows)
	}
}
