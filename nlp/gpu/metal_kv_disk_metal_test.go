//go:build darwin && cgo

package gpu

import (
	"context"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

type diskRun struct {
	token, cached, prefilled int
	logits                   []float64
}

// runDiskPrompt serves one prompt on a fresh decoder and closes it, which
// writes the cached pages when a disk cache is configured.
func runDiskPrompt(t *testing.T, raw *gguf.RawFileHandle, prompt []int, options ...MetalBatchOption) diskRun {
	t.Helper()
	const ctxSize = 256
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, ctxSize, append([]MetalBatchOption{WithMetalKVPoolBytes(32 << 20)}, options...)...)
	if err != nil {
		t.Fatal(err)
	}
	probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
	s, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 64})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	sampler := &prefixProbeSampler{}
	stream, err := s.Submit(context.Background(), BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
	if err != nil {
		s.Close()
		t.Fatal(err)
	}
	token, err := stream.Next(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Next(context.Background()); err != io.EOF {
		t.Fatalf("stream finished with %v", err)
	}
	cached := stream.CachedPromptTokens()
	s.Close()
	return diskRun{token, cached, probe.prefilled, sampler.logits}
}

func diskPrompt(n int) []int {
	prompt := make([]int, n)
	for i := range prompt {
		prompt[i] = 3 + i*11%97
	}
	return prompt
}

func sameDiskLogits(t *testing.T, name string, got, want diskRun) {
	t.Helper()
	if got.token != want.token || len(got.logits) == 0 || len(got.logits) != len(want.logits) {
		t.Fatalf("%s: token %d, want %d; %d logits, want %d", name, got.token, want.token, len(got.logits), len(want.logits))
	}
	for j, v := range got.logits {
		if !(math.Abs(v-want.logits[j]) <= 0.008*max(1, math.Abs(want.logits[j]))) {
			t.Fatalf("%s: logit %d = %g, want %g", name, j, v, want.logits[j])
		}
	}
}

func diskFiles(t *testing.T, dir string) []string {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(dir, "*", "*"))
	if err != nil {
		t.Fatal(err)
	}
	return files
}

func TestMetalKVDiskStreamNamespace(t *testing.T) {
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024}
	raw := mappedLlamaFixtureWith(t, cfg, nil)
	key := func(fast, stream bool, rows int) metalKVHash {
		d := Decoder{fastCachedAttention: fast, mlaStreamPrefill: stream}
		var config metalBatchConfig
		if rows > 0 {
			WithMetalFastCachedAttentionRows(rows)(&config)
		} else {
			WithMetalFastCachedAttention()(&config)
		}
		hash, err := metalKVNamespace(raw, &d, config)
		if err != nil {
			t.Fatal(err)
		}
		return hash
	}
	if key(false, false, 0) != key(false, true, 2048) {
		t.Fatal("stream capability changed the default cache namespace")
	}
	if key(true, false, 0) == key(true, true, 512) {
		t.Fatal("streamed and previous fast prefills share a disk cache namespace")
	}

	if key(true, true, 0) != key(true, true, 512) || key(true, true, 1023) != key(true, true, 512) {
		t.Fatal("ordinary physical widths must retain the fast-mode namespace")
	}
	if key(true, true, 1024) == key(true, true, 512) || key(true, true, 2048) == key(true, true, 1024) {
		t.Fatal("wide physical tiles share a disk namespace")
	}
	var cfgWide metalBatchConfig
	WithMetalFastCachedAttentionRows(2048)(&cfgWide)
	d := Decoder{fastCachedAttention: true, mlaStreamPrefill: true, maxLen: 65536}
	prev, err := metalKVNamespace(raw, &d, cfgWide)
	if err != nil {
		t.Fatal(err)
	}
	d.mlaLongPrefill = true
	next, err := metalKVNamespace(raw, &d, cfgWide)
	if err != nil {
		t.Fatal(err)
	}
	if prev == next {
		t.Fatal("long streamed prefill shares its predecessor's disk namespace")
	}

}

func TestMetalKVDiskAttentionMode(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}
	raw := mappedLlamaFixtureWith(t, cfg, nil)
	prompt := diskPrompt(3*metalKVPageTokens + 5)
	disk := WithMetalKVDiskCache(t.TempDir(), 0, 0)
	runDiskPrompt(t, raw, prompt, disk)
	fast := runDiskPrompt(t, raw, prompt, disk, WithMetalFastCachedAttention())
	if fast.cached != 0 {
		t.Fatalf("changed attention mode reused %d tokens", fast.cached)
	}
	repeat := runDiskPrompt(t, raw, prompt, disk, WithMetalFastCachedAttention())
	if repeat.cached != 3*metalKVPageTokens {
		t.Fatalf("same attention mode reused %d tokens", repeat.cached)
	}
}

func TestMetalKVDiskCacheAcrossRestarts(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}
	raw := mappedLlamaFixtureWith(t, cfg, nil)
	prompt := diskPrompt(3*metalKVPageTokens + 5)
	dir := t.TempDir()

	cold := runDiskPrompt(t, raw, prompt)
	first := runDiskPrompt(t, raw, prompt, WithMetalKVDiskCache(dir, 0, 0))
	if first.cached != 0 {
		t.Fatalf("empty disk cache reused %d tokens", first.cached)
	}
	sameDiskLogits(t, "first", first, cold)
	// The prompt and its token commit three full pages.
	if n := len(diskFiles(t, dir)); n != 3 {
		t.Fatalf("closing wrote %d page files, want 3", n)
	}

	warm := runDiskPrompt(t, raw, prompt, WithMetalKVDiskCache(dir, 0, 0))
	if warm.cached != 3*metalKVPageTokens || warm.prefilled != len(prompt)-1-warm.cached {
		t.Fatalf("restart reused %d tokens and prefilled %d", warm.cached, warm.prefilled)
	}
	sameDiskLogits(t, "warm", warm, cold)

	// A stored run shorter than the minimum is not worth loading.
	short := runDiskPrompt(t, raw, prompt, WithMetalKVDiskCache(dir, 0, 4*metalKVPageTokens))
	if short.cached != 0 {
		t.Fatalf("minimum of four pages still reused %d tokens", short.cached)
	}

	// A damaged file ends the stored run there and is removed.
	files := diskFiles(t, dir)
	slices.Sort(files)
	damaged := files[0]
	data, err := os.ReadFile(damaged)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)/3] ^= 0xff
	if err := os.WriteFile(damaged, data, 0o644); err != nil {
		t.Fatal(err)
	}
	repaired := runDiskPrompt(t, raw, prompt, WithMetalKVDiskCache(dir, 0, 0))
	sameDiskLogits(t, "damaged", repaired, cold)
	if repaired.cached%metalKVPageTokens != 0 || repaired.cached >= 3*metalKVPageTokens {
		t.Fatalf("damaged cache reused %d tokens", repaired.cached)
	}

	// Another checkpoint with the same layout never sees these pages.
	other, err := nlp.NewLlama(cfg, 8)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(other)
	otherRaw := mappedQuantFixture(t, meta, tensors, nil)
	foreign := runDiskPrompt(t, otherRaw, prompt, WithMetalKVDiskCache(dir, 0, 0))
	if foreign.cached != 0 {
		t.Fatalf("another checkpoint reused %d tokens", foreign.cached)
	}
}

func TestMetalKVDiskCacheSizeCap(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}
	raw := mappedLlamaFixtureWith(t, cfg, nil)
	dir := t.TempDir()
	runDiskPrompt(t, raw, diskPrompt(3*metalKVPageTokens+5), WithMetalKVDiskCache(dir, 0, 0))
	files := diskFiles(t, dir)
	info, err := os.Stat(files[0])
	if err != nil {
		t.Fatal(err)
	}
	shortDir := t.TempDir()
	runDiskPrompt(t, raw, diskPrompt(65), WithMetalKVDiskCache(shortDir, 0, 96))
	if files := diskFiles(t, shortDir); len(files) != 0 {
		t.Fatalf("saved a short prompt in %v", files)
	}
	cappedDir := t.TempDir()
	capped := WithMetalKVDiskCache(cappedDir, 2*info.Size(), 0)
	prompt := diskPrompt(3*metalKVPageTokens + 5)
	runDiskPrompt(t, raw, prompt, capped)
	if got := runDiskPrompt(t, raw, prompt, capped); got.cached != 2*metalKVPageTokens {
		t.Fatalf("capped prefix reused %d", got.cached)
	}
	// Room for two pages: the next start trims the oldest file.
	runDiskPrompt(t, raw, diskPrompt(5), WithMetalKVDiskCache(dir, 2*info.Size(), 0))
	if n := len(diskFiles(t, dir)); n != 2 {
		t.Fatalf("%d files under a two-page cap", n)
	}
}

// TestMetalKVDiskCacheReloadsEvictedPages fills a small pool so a second
// prompt evicts the first one's pages; serving the first prompt again
// loads them back from disk within the same run.
func TestMetalKVDiskCacheReloadsEvictedPages(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}
	raw := mappedLlamaFixtureWith(t, cfg, nil)
	const pageBytes = metalKVPageTokens * 256 * 2 * 2 * 2 // tokens × kvDim × K,V × f16 × layers
	run := func(dir string) []diskRun {
		options := []MetalBatchOption{WithMetalKVPoolBytes(8 * pageBytes)}
		if dir != "" {
			options = append(options, WithMetalKVDiskCache(dir, 0, 0))
		}
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, 256, options...)
		if err != nil {
			t.Fatal(err)
		}
		probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
		s, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 64})
		if err != nil {
			dec.Close()
			t.Fatal(err)
		}
		defer s.Close()
		first := diskPrompt(3*metalKVPageTokens + 5)
		second := make([]int, 7*metalKVPageTokens+3)
		for i := range second {
			second[i] = 100 - i%23
		}
		var out []diskRun
		for _, prompt := range [][]int{first, second, first} {
			before := probe.prefilled
			sampler := &prefixProbeSampler{}
			stream, err := s.Submit(context.Background(), BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
			if err != nil {
				t.Fatal(err)
			}
			token, err := stream.Next(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			if _, err := stream.Next(context.Background()); err != io.EOF {
				t.Fatalf("stream finished with %v", err)
			}
			out = append(out, diskRun{token, stream.CachedPromptTokens(), probe.prefilled - before, sampler.logits})
		}
		return out
	}
	plain := run("")
	if plain[2].cached != 0 {
		t.Fatalf("the second prompt left %d tokens of the first cached; the pool is too large to evict", plain[2].cached)
	}
	disk := run(t.TempDir())
	if disk[2].cached != 3*metalKVPageTokens {
		t.Fatalf("reloaded %d evicted tokens, want %d", disk[2].cached, 3*metalKVPageTokens)
	}
	for i := range disk {
		sameDiskLogits(t, "evicted", disk[i], plain[i])
	}
}

// TestGGUFKVIdentitySeesMiddleTensors changes one tensor in the middle of
// a checkpoint, outside the first and last MiB that Fingerprint samples.
func TestGGUFKVIdentitySeesMiddleTensors(t *testing.T) {
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 6, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}
	base, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(base)
	a := mappedQuantFixture(t, meta, tensors, nil)
	w := tensors["blk.3.ffn_down.weight"]
	shape := w.Shape()
	// A single edit outside the middle 4 KiB must also invalidate KV.
	i, j := shape[0]/4, shape[1]/4
	w.SetF64(1+w.AtF64(i, j), i, j)
	b := mappedQuantFixture(t, meta, tensors, nil)
	fa, err := a.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	fb, err := b.Fingerprint()
	if err != nil {
		t.Fatal(err)
	}
	if fa != fb {
		t.Fatal("the fixture changes bytes that Fingerprint samples; move the change to the middle")
	}
	ia, err := ggufKVIdentity(a)
	if err != nil {
		t.Fatal(err)
	}
	ib, err := ggufKVIdentity(b)
	if err != nil {
		t.Fatal(err)
	}
	if ia == ib {
		t.Fatal("KV identity misses a changed middle tensor")
	}
}

func TestMetalKVDiskSeparatesAdapterWeights(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 256, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
	base, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(base)
	raw := mappedQuantFixture(t, meta, tensors, nil)
	dir := t.TempDir()
	run := func(seed uint64) diskRun {
		a := loraFixtureAdapter(t, tensors, cfg.Layers, 4, 8, seed, "attn_k", "attn_v")
		return runDiskPrompt(t, raw, diskPrompt(70), WithMetalLoRA(a, 1), WithMetalKVDiskCache(dir, 0, 0))
	}
	cold, warm, other := run(1), run(1), run(2)
	if warm.cached != 64 || other.cached != 0 {
		t.Fatalf("same adapter reused %d, different adapter reused %d", warm.cached, other.cached)
	}
	sameDiskLogits(t, "same adapter", warm, cold)
}

// Q8 pages round-trip through the disk cache, and a binary16 pool never
// loads them: the two formats store different bytes for one prefix.
func TestMetalKVDiskCacheStoresQ8Pages(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024, Eps: 1e-5, RopeBase: 10000}
	raw := mappedLlamaFixtureWith(t, cfg, nil)
	prompt := diskPrompt(3*metalKVPageTokens + 5)
	dir := t.TempDir()
	cold := runDiskPrompt(t, raw, prompt, WithMetalKVQ8())
	runDiskPrompt(t, raw, prompt, WithMetalKVQ8(), WithMetalKVDiskCache(dir, 0, 0))
	files := diskFiles(t, dir)
	if len(files) != 3 {
		t.Fatalf("closing wrote %d page files, want 3", len(files))
	}
	info, err := os.Stat(files[0])
	if err != nil {
		t.Fatal(err)
	}
	// Two layers, K and V, 34 bytes per channel of a 256-wide KV row.
	if pages := int64(2 * 2 * 34 * 256); info.Size() < pages || info.Size() > pages+256 {
		t.Fatalf("Q8 page file holds %d bytes, want %d plus a header", info.Size(), pages)
	}
	warm := runDiskPrompt(t, raw, prompt, WithMetalKVQ8(), WithMetalKVDiskCache(dir, 0, 0))
	if warm.cached != 3*metalKVPageTokens {
		t.Fatalf("restart reused %d Q8 tokens", warm.cached)
	}
	sameDiskLogits(t, "warm Q8", warm, cold)
	if binary16 := runDiskPrompt(t, raw, prompt, WithMetalKVDiskCache(dir, 0, 0)); binary16.cached != 0 {
		t.Fatalf("a binary16 pool loaded %d tokens of Q8 pages", binary16.cached)
	}
	// Sharing the directory must not discard the other format's files.
	if again := runDiskPrompt(t, raw, prompt, WithMetalKVQ8(), WithMetalKVDiskCache(dir, 0, 0)); again.cached != 3*metalKVPageTokens {
		t.Fatalf("after a binary16 run, Q8 reused %d tokens", again.cached)
	}

	// Four-bit values share the key format, but not the files.
	mixed := runDiskPrompt(t, raw, prompt, WithMetalKVQ8Q4(), WithMetalKVDiskCache(dir, 0, 0))
	if mixed.cached != 0 {
		t.Fatalf("a pool with four-bit values loaded %d tokens of Q8 pages", mixed.cached)
	}
	var sizes []int64
	for _, file := range diskFiles(t, dir) {
		if !slices.Contains(files, file) {
			info, err := os.Stat(file)
			if err != nil {
				t.Fatal(err)
			}
			sizes = append(sizes, info.Size())
		}
	}
	// 34 bytes per key channel and 20 per value channel.
	pages := int64(2 * (34 + 20) * 256)
	if small := slices.Index(sizes, slices.Min(sizes)); sizes[small] < pages || sizes[small] > pages+256 {
		t.Fatalf("page file with four-bit values holds %d bytes, want %d plus a header", sizes[small], pages)
	}
	again := runDiskPrompt(t, raw, prompt, WithMetalKVQ8Q4(), WithMetalKVDiskCache(dir, 0, 0))
	if again.cached != 3*metalKVPageTokens {
		t.Fatalf("restart reused %d tokens with four-bit values", again.cached)
	}
	sameDiskLogits(t, "warm four-bit values", again, mixed)
}

// The automatic context follows the free memory of each launch. It must not
// hide the pages of the launch before, unless it changes the rotary factors.
func TestMetalKVDiskNamespaceIgnoresContext(t *testing.T) {
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 256, Dim: 512, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 1024}, nil)
	key := func(d Decoder) metalKVHash {
		hash, err := metalKVNamespace(raw, &d, metalBatchConfig{})
		if err != nil {
			t.Fatal(err)
		}
		return hash
	}
	base := Decoder{maxLen: 4096, rotaryGain: 1, invHost: []float32{1, 0.5}}
	other := base
	other.maxLen = 8192
	if key(base) != key(other) {
		t.Fatal("another context length hides stored pages")
	}
	other.invHost = []float32{1, 0.25}
	if key(base) == key(other) {
		t.Fatal("other rotary frequencies share stored pages")
	}
	other = base
	other.rotaryGain = 1.2
	if key(base) == key(other) {
		t.Fatal("another rotary gain shares stored pages")
	}
	base.mla, other = true, base
	other.mla, other.maxLen = true, 65536
	if key(base) == key(other) {
		t.Fatal("latent attention evaluates long contexts differently")
	}
}
