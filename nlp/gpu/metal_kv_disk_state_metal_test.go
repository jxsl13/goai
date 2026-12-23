//go:build darwin && cgo

package gpu

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
)

const diskStateCtx = 256

func diskStatePrompt(n int) []int {
	prompt := make([]int, n)
	for i := range prompt {
		prompt[i] = 1 + i*i%13
	}
	return prompt
}

// runDiskStatePrompts serves the prompts one after another on a fresh
// decoder that checkpoints every full page boundary it stops at.
func runDiskStatePrompts(t *testing.T, raw *gguf.RawFileHandle, slots int, prompts [][]int, options ...MetalBatchOption) []diskRun {
	t.Helper()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, slots, diskStateCtx, append([]MetalBatchOption{WithMetalKVPoolBytes(32 << 20)}, options...)...)
	if err != nil {
		t.Fatal(err)
	}
	probe := &prefixProbeDecoder{batchedMetalDecoder: dec.(*batchedMetalDecoder)}
	s, err := NewBatchScheduler(probe, BatchSchedulerConfig{ReusePrompt: true, TokenBudget: 64, CheckpointInterval: metalKVPageTokens})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	var out []diskRun
	for _, prompt := range prompts {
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

// diskFilesBySize splits the cache files into pages and recurrent states.
func diskFilesBySize(t *testing.T, raw *gguf.RawFileHandle, dir string) (pages, states []string) {
	t.Helper()
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, diskStateCtx, WithMetalKVPoolBytes(32<<20))
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Close()
	state := metalKVDiskHeader + dec.(*batchedMetalDecoder).model.promptSnapshotBytes()
	for _, name := range diskFiles(t, dir) {
		info, err := os.Stat(name)
		if err != nil {
			t.Fatal(err)
		}
		if info.Size() == state {
			states = append(states, name)
		} else {
			pages = append(pages, name)
		}
	}
	return pages, states
}

func TestMetalKVDiskRestoresRecurrentState(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := batchPrefixFixture(t, "qwen35", diskStateCtx)
	saved := diskStatePrompt(3*metalKVPageTokens + 5)
	next := slices.Clone(saved)
	next = append(next[:3*metalKVPageTokens+2], 9, 8, 7, 6, 5)
	const shared = 3 * metalKVPageTokens
	cold := runDiskStatePrompts(t, raw, 1, [][]int{next})[0]
	memory := runDiskStatePrompts(t, raw, 1, [][]int{saved, next})[1]
	if cold.cached != 0 || memory.cached != shared {
		t.Fatalf("without a disk cache: %d and %d cached tokens", cold.cached, memory.cached)
	}

	fill := func() string {
		dir := t.TempDir()
		runDiskStatePrompts(t, raw, 1, [][]int{saved}, WithMetalKVDiskCache(dir, 0, 0))
		return dir
	}
	restart := func(dir string, options ...MetalBatchOption) diskRun {
		return runDiskStatePrompts(t, raw, 1, [][]int{next}, append(options, WithMetalKVDiskCache(dir, 0, 0))...)[0]
	}
	dir := fill()
	pages, states := diskFilesBySize(t, raw, dir)
	// The periodic state at one page stays in memory only.
	if len(pages) != 3 || len(states) != 2 {
		t.Fatalf("stored %d pages and %d states, want 3 and 2", len(pages), len(states))
	}
	warm := restart(dir)
	if warm.cached != shared || warm.prefilled != memory.prefilled || warm.token != memory.token || !slices.Equal(warm.logits, memory.logits) {
		t.Fatalf("restart reused %d tokens and prefilled %d; logits differ from reuse in memory", warm.cached, warm.prefilled)
	}

	// A prompt that leaves the saved one earlier uses the state before.
	early := slices.Clone(next)
	early[2*metalKVPageTokens+3]++
	if got := runDiskStatePrompts(t, raw, 1, [][]int{early}, WithMetalKVDiskCache(fill(), 0, 0))[0]; got.cached != 2*metalKVPageTokens {
		t.Fatalf("a prompt with another third page reused %d tokens", got.cached)
	}

	// Cache files sort by hash, not by prompt depth. Damage the state at
	// the requested boundary and leave the preceding checkpoint intact.
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, diskStateCtx, WithMetalKVPoolBytes(32<<20), WithMetalKVDiskCache(dir, 0, 0))
	if err != nil {
		t.Fatal(err)
	}
	model := dec.(*batchedMetalDecoder)
	key := model.paged.rootFor("")
	for chunk := range slices.Chunk(saved[:shared], metalKVPageTokens) {
		key = metalPrefixHash(key, chunk)
	}
	relative, err := filepath.Rel(dir, model.disk.path(metalStateKey(key)))
	dec.Close()
	if err != nil {
		t.Fatal(err)
	}

	for name, spoil := range map[string]func(pages []string, deep string){
		"missing state": func(_ []string, deep string) {
			if err := os.Remove(deep); err != nil {
				t.Fatal(err)
			}
		},
		"damaged state": func(_ []string, deep string) { damageDiskFile(t, deep) },
		"missing page": func(pages []string, _ string) {
			if err := os.Remove(pages[1]); err != nil {
				t.Fatal(err)
			}
		},
		"damaged page":   func(pages []string, _ string) { damageDiskFile(t, pages[1]) },
		"state as page":  func(pages []string, deep string) { copyDiskFile(t, deep, pages[0]) },
		"page and state": func(pages []string, deep string) { damageDiskFile(t, pages[0]); damageDiskFile(t, deep) },
	} {
		t.Run(name, func(t *testing.T) {
			dir := fill()
			pages, _ := diskFilesBySize(t, raw, dir)
			spoil(pages, filepath.Join(dir, relative))
			got := restart(dir)
			if got.cached >= shared {
				t.Fatalf("reused %d tokens", got.cached)
			}
			if (name == "missing state" || name == "damaged state") && got.cached != shared-metalKVPageTokens {
				t.Fatalf("reused %d tokens, want the preceding checkpoint at %d", got.cached, shared-metalKVPageTokens)
			}
			sameDiskLogits(t, name, got, cold)
			// The run replaces what was lost. Pages are only read with an
			// intact state, so two damaged files take two runs to find.
			again := restart(dir)
			if name == "page and state" && again.cached < shared {
				again = restart(dir)
			}
			if again.cached != shared {
				t.Fatalf("a repaired cache reused %d tokens", again.cached)
			}
		})
	}
}

func damageDiskFile(t *testing.T, name string) {
	t.Helper()
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)/2] ^= 0xff
	if err := os.WriteFile(name, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func copyDiskFile(t *testing.T, from, to string) {
	t.Helper()
	data, err := os.ReadFile(from)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Clean(to), data, 0o600); err != nil {
		t.Fatal(err)
	}
}

// Two saved prompts share a stem, so the longer one has the states of both
// on its chain. Losing its own falls back to those of the shorter one.
func TestMetalKVDiskFallsBackToEarlierState(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := batchPrefixFixture(t, "qwen35", diskStateCtx)
	long := diskStatePrompt(5*metalKVPageTokens + 5)
	short := long[:2*metalKVPageTokens+4]
	dir := t.TempDir()
	disk := WithMetalKVDiskCache(dir, 0, 0)
	runDiskStatePrompts(t, raw, 1, [][]int{short}, disk)
	shortPages, first := diskFilesBySize(t, raw, dir)
	if got := runDiskStatePrompts(t, raw, 1, [][]int{long}, disk)[0]; got.cached != 2*metalKVPageTokens {
		t.Fatalf("the longer prompt reused %d tokens", got.cached)
	}
	_, both := diskFilesBySize(t, raw, dir)
	if len(first) != 2 || len(both) != 4 {
		t.Fatalf("stored %d and then %d states, want 2 and 4", len(first), len(both))
	}
	for _, name := range both {
		if !slices.Contains(first, name) {
			os.Remove(name)
		}
	}
	if got := runDiskStatePrompts(t, raw, 1, [][]int{long}, disk)[0]; got.cached != 2*metalKVPageTokens {
		t.Fatalf("without the deeper state the prompt reused %d tokens", got.cached)
	}
	// Two pages are below a minimum of three, five are not.
	short3 := WithMetalKVDiskCache(dir, 0, 3*metalKVPageTokens)
	if got := runDiskStatePrompts(t, raw, 1, [][]int{short}, short3)[0]; got.cached != 0 {
		t.Fatalf("a minimum of three pages still restored %d tokens", got.cached)
	}
	if got := runDiskStatePrompts(t, raw, 1, [][]int{long}, short3)[0]; got.cached != 5*metalKVPageTokens {
		t.Fatalf("restored %d tokens, want all five pages", got.cached)
	}
	// So does losing the pages after it.
	pages, _ := diskFilesBySize(t, raw, dir)
	for _, name := range pages {
		if !slices.Contains(shortPages, name) {
			damageDiskFile(t, name)
		}
	}
	if got := runDiskStatePrompts(t, raw, 1, [][]int{long}, disk)[0]; got.cached != 2*metalKVPageTokens {
		t.Fatalf("without the later pages the prompt reused %d tokens", got.cached)
	}
}

// A state evicted from its memory budget comes back from disk while its
// attention pages are still resident.
func TestMetalKVDiskReloadsEvictedState(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := batchPrefixFixture(t, "qwen35", diskStateCtx)
	prompt := diskStatePrompt(3*metalKVPageTokens + 5)
	var rows []int32
	for _, token := range prompt[:3*metalKVPageTokens] {
		rows = append(rows, int32(token))
	}
	for _, disk := range []bool{false, true} {
		options := []MetalBatchOption{WithMetalKVPoolBytes(32 << 20)}
		if disk {
			options = append(options, WithMetalKVDiskCache(t.TempDir(), 0, 0))
		}
		dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, diskStateCtx, options...)
		if err != nil {
			t.Fatal(err)
		}
		b := dec.(*batchedMetalDecoder)
		seq := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		if _, err := b.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{rows}); err != nil {
			t.Fatal(err)
		}
		seq.rememberBlockPrefix(prompt[:3*metalKVPageTokens], tailCheckpoint)
		seq.Release()
		b.mu.Lock()
		// Spend the budget on other snapshots.
		b.checkpointBytes = metalPrefixCheckpointBytes
		b.releasePrefixState(b.allocatePrefixState())
		b.checkpointBytes = 0
		if b.paged.states.Len() != 0 {
			t.Fatal("the checkpoint survived a full budget")
		}
		b.mu.Unlock()
		used := b.checkpointBytes
		again := b.NewSequenceForPrompt(prompt).(*metalBatchSequence)
		want := 0
		if disk {
			want = 3 * metalKVPageTokens
		}
		if again.Len() != want {
			t.Fatalf("disk %v: reused %d tokens, want %d", disk, again.Len(), want)
		}
		again.Release()
		if disk {
			// What is in memory now is not read a second time.
			size := b.checkpointBytes - used
			b.NewSequenceForPrompt(prompt).Release()
			if size <= 0 || b.checkpointBytes != used+size {
				t.Fatalf("checkpoints take %d and then %d bytes", used+size, b.checkpointBytes)
			}
		}
		dec.Close()
	}
}

// A page that leaves the pool takes its state along.
func TestMetalKVDiskKeepsStateOfEvictedPage(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := batchPrefixFixture(t, "qwen35", diskStateCtx)
	dec, err := NewBatchedQuantMetalFromGGUF(raw, 1, diskStateCtx, WithMetalKVPoolBytes(32<<20))
	if err != nil {
		t.Fatal(err)
	}
	pool := WithMetalKVPoolBytes(8 * dec.(*batchedMetalDecoder).paged.layout.pageBytes)
	dec.Close()
	first := diskStatePrompt(3*metalKVPageTokens + 5)
	second := make([]int, 7*metalKVPageTokens+3)
	for i := range second {
		second[i] = 40 - i%23
	}
	prompts := [][]int{first, second, first}
	if got := runDiskStatePrompts(t, raw, 1, prompts, pool)[2]; got.cached != 0 {
		t.Fatalf("the second prompt left %d tokens of the first cached; the pool is too large to evict", got.cached)
	}
	if got := runDiskStatePrompts(t, raw, 1, prompts, pool, WithMetalKVDiskCache(t.TempDir(), 0, 0))[2]; got.cached != 3*metalKVPageTokens {
		t.Fatalf("reloaded %d evicted tokens, want %d", got.cached, 3*metalKVPageTokens)
	}
}

// Pages beyond the longest prefix that fits with its state would only push
// out usable ones.
func TestMetalKVDiskLeavesRoomForState(t *testing.T) {
	c := &metalKVDisk{pageBytes: 1000 - metalKVDiskHeader, stateBytes: 5000 - metalKVDiskHeader}
	for _, tc := range []struct {
		limit int64
		pages int
		want  bool
	}{{0, 1 << 20, true}, {-1, 0, false}, {8000, 3, true}, {8000, 4, false}, {5999, 1, false}} {
		c.maxBytes = tc.limit
		if got := c.reachable(tc.pages); got != tc.want {
			t.Errorf("limit %d, %d pages: %v", tc.limit, tc.pages, got)
		}
	}
}

// With room for one of a prompt's two states, the other one has to go, not
// the pages both need. The first start writes everything, so the second
// decoder finds its files in the order an earlier run left.
func TestMetalKVDiskTrimsStatesBeforeTheirPages(t *testing.T) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires Metal tier-2 argument buffers")
	}
	raw := batchPrefixFixture(t, "qwen35", diskStateCtx)
	prompts := [][]int{diskStatePrompt(5*metalKVPageTokens + 7)}
	full := t.TempDir()
	runDiskStatePrompts(t, raw, 1, prompts, WithMetalKVDiskCache(full, 0, 0))
	pages, states := diskFilesBySize(t, raw, full)
	if len(pages) != 5 || len(states) != 2 {
		t.Fatalf("stored %d pages and %d states, want 5 and 2", len(pages), len(states))
	}
	var limit int64
	for _, name := range append(pages, states[0]) {
		info, err := os.Stat(name)
		if err != nil {
			t.Fatal(err)
		}
		limit += info.Size()
	}
	for _, tc := range []struct {
		name string
		dir  func() string
	}{
		{"trimmed when stored", t.TempDir},
		{"trimmed at the next start", func() string { return full }},
	} {
		dir := tc.dir()
		capped := WithMetalKVDiskCache(dir, limit, 0)
		if dir != full {
			runDiskStatePrompts(t, raw, 1, prompts, capped)
		}
		if got := runDiskStatePrompts(t, raw, 1, prompts, capped)[0]; got.cached != 5*metalKVPageTokens {
			t.Errorf("%s: restored %d tokens, want %d", tc.name, got.cached, 5*metalKVPageTokens)
		}
	}
}
