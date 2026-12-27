//go:build darwin && cgo

package gpu

import (
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
)

func batchLogits(t *testing.T, dec gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence, ids []int32) []float32 {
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

func prefillChunks(t *testing.T, dec gpudecode.BatchedLlama, seqs []gpudecode.BatchSequence, prompts [][]int32, chunk int) {
	t.Helper()
	longest := 0
	for _, prompt := range prompts {
		longest = max(longest, len(prompt))
	}
	for pos := 0; pos < longest; pos += chunk {
		var live []gpudecode.BatchSequence
		var chunks [][]int32
		for i, prompt := range prompts {
			if pos < len(prompt) {
				live = append(live, seqs[i])
				chunks = append(chunks, prompt[pos:min(pos+chunk, len(prompt))])
			}
		}
		prefiller, ok := dec.(gpudecode.BatchedLlamaPrefiller)
		if !ok {
			t.Fatal("decoder has no batch prefill")
		}
		if _, err := prefiller.Prefill(live, chunks); err != nil {
			t.Fatal(err)
		}
	}
}

// A paged Q8 pool stores the same bytes as the contiguous single-slot Q8
// cache, so a Qwen3.5 sequence gets the same logits from either.
func TestMetalPagedQ8QwenMatchesContiguousQ8(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const ctxSize = 1152
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	prompt := make([]int32, 515)
	for j := range prompt {
		prompt[j] = int32(7 + (j*5)%29)
	}
	for _, chunk := range []int{16, 515} {
		contiguous, err := NewSingleMetalBatchDecoder(raw, ctxSize, WithQwen35Q8KV())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(contiguous.Close)
		paged, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, WithMetalKVPoolBytes(32<<20), WithMetalKVQ8())
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(paged.Close)
		binary16, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, WithMetalKVPoolBytes(32<<20))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(binary16.Close)
		a, b, c := contiguous.NewSequence(), paged.NewSequence(), binary16.NewSequence()
		prefillChunks(t, contiguous, []gpudecode.BatchSequence{a}, [][]int32{prompt}, chunk)
		prefillChunks(t, paged, []gpudecode.BatchSequence{b}, [][]int32{prompt}, chunk)
		prefillChunks(t, binary16, []gpudecode.BatchSequence{c}, [][]int32{prompt}, chunk)
		for _, id := range []int32{18, 19, 23} {
			want := batchLogits(t, contiguous, []gpudecode.BatchSequence{a}, []int32{id})
			got := batchLogits(t, paged, []gpudecode.BatchSequence{b}, []int32{id})
			f16 := batchLogits(t, binary16, []gpudecode.BatchSequence{c}, []int32{id})
			for i, v := range want {
				if !(math.Abs(float64(got[i]-v)) <= 0.008*max(1, math.Abs(float64(v)))) {
					t.Fatalf("chunk %d token %d: paged Q8 logit %d = %g, contiguous Q8 %g", chunk, id, i, got[i], v)
				}
			}
			if slices.Equal(got, f16) {
				t.Fatalf("chunk %d: paged Q8 logits equal the binary16 pool", chunk)
			}
		}
	}
}

// A dense model serves several sequences from a Q8 pool that holds 1.88
// times the pages of a binary16 pool with the same budget.
func TestMetalPagedQ8DenseTracksBinary16(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const ctxSize = 1024
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: ctxSize, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	const budget = 8 << 20
	open := func(options ...MetalBatchOption) *batchedMetalDecoder {
		t.Helper()
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 3, ctxSize, options...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(dec.Close)
		return dec.(*batchedMetalDecoder)
	}
	binary16, q8 := open(WithMetalKVPoolBytes(budget)), open(WithMetalKVPoolBytes(budget), WithMetalKVQ8())
	q8q4 := open(WithMetalKVPoolBytes(budget), WithMetalKVQ8Q4())
	// Decoder paths that do not read pages must refuse the byte slabs.
	if q8.model.kvStorage != kvQ8 {
		t.Fatalf("Q8 pool decoder reports %v storage", q8.model.kvStorage)
	}
	if want := binary16.paged.layout.pages * 64 / 34; q8.paged.layout.pages != want {
		t.Fatalf("Q8 pool holds %d pages, want %d", q8.paged.layout.pages, want)
	}
	if want := binary16.paged.layout.pages * 128 / 54; q8q4.paged.layout.pages != want {
		t.Fatalf("pool with four-bit values holds %d pages, want %d", q8q4.paged.layout.pages, want)
	}
	prompts := [][]int32{make([]int32, 300), make([]int32, 33), make([]int32, 1)}
	for i, prompt := range prompts {
		for j := range prompt {
			prompt[j] = int32(5 + (j*7+i*3)%41)
		}
	}
	a, b, c := make([]gpudecode.BatchSequence, 3), make([]gpudecode.BatchSequence, 3), make([]gpudecode.BatchSequence, 3)
	for i := range a {
		a[i], b[i], c[i] = binary16.NewSequence(), q8.NewSequence(), q8q4.NewSequence()
	}
	prefillChunks(t, binary16, a, prompts, 300)
	prefillChunks(t, q8, b, prompts, 300)
	prefillChunks(t, q8q4, c, prompts, 300)
	ids := []int32{9, 10, 11}
	want, got := batchLogits(t, binary16, a, ids), batchLogits(t, q8, b, ids)
	mixed := batchLogits(t, q8q4, c, ids)
	var worst, worstMixed, scale float64
	for i, v := range want {
		worst = max(worst, math.Abs(float64(got[i]-v)))
		worstMixed = max(worstMixed, math.Abs(float64(mixed[i]-v)))
		scale = max(scale, math.Abs(float64(v)))
	}
	if worst > 0.02*scale || slices.Equal(got, want) {
		t.Fatalf("Q8 pool logits differ by %g (largest logit %g)", worst, scale)
	}
	if worstMixed > 0.15*scale || slices.Equal(mixed, got) {
		t.Fatalf("logits with four-bit values differ by %g (largest logit %g)", worstMixed, scale)
	}
}

// Q8 storage only exists for the paged pool: a decoder without a pool
// budget must refuse it rather than allocate binary16 caches.
func TestMetalKVQ8NeedsPool(t *testing.T) {
	if _, err := (metalBatchConfig{q8KV: true}).poolLayout(2, 128, 4); err == nil {
		t.Fatal("Q8 KV without a pool was accepted")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
	for _, arch := range []string{"dense", "qwen35"} {
		if arch == "qwen35" {
			raw = batchPrefixFixture(t, "qwen35", 256)
		}
		if dec, err := NewBatchedQuantMetalFromGGUF(raw, 2, 256, WithMetalKVQ8()); err == nil {
			dec.Close()
			t.Fatalf("%s: Q8 KV without a pool built a decoder", arch)
		}
	}
}

// Qwen3.5 reads four-bit values from its attention pages, after one tiled
// prompt and after short chunks.
func TestMetalPagedQ8Q4Qwen(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	const ctxSize = 1152
	prompt := make([]int32, 515)
	for j := range prompt {
		prompt[j] = int32(7 + (j*5)%29)
	}
	raw := batchPrefixFixture(t, "qwen35", ctxSize)
	run := func(chunk int, options ...MetalBatchOption) []float32 {
		t.Helper()
		dec, err := NewBatchedMetalFromGGUF(raw, 3, ctxSize, append(options, WithMetalKVPoolBytes(32<<20))...)
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		seq := []gpudecode.BatchSequence{dec.NewSequence()}
		prefillChunks(t, dec, seq, [][]int32{prompt}, chunk)
		return batchLogits(t, dec, seq, []int32{18})
	}
	differ := func(a, b []float32) (worst float64) {
		for i, v := range a {
			worst = max(worst, math.Abs(float64(v-b[i])))
		}
		return worst
	}
	binary16, tiled, short := run(515), run(515, WithMetalKVQ8Q4()), run(16, WithMetalKVQ8Q4())
	scale := differ(binary16, make([]float32, len(binary16)))
	if d := differ(binary16, tiled); d == 0 || !(d <= 0.1*scale) {
		t.Errorf("four-bit values change logits by %g (largest logit %g)", d, scale)
	}
	if d := differ(short, tiled); !(d <= 0.02*scale) {
		t.Errorf("short chunks and one tile differ by %g (largest logit %g)", d, scale)
	}
}
