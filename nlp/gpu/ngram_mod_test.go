package gpu

import (
	"slices"
	"testing"
)

func TestNgramModChain(t *testing.T) {
	cfg := NgramLookup{Mode: NgramMod, Size: 2, MinDraft: 3, Draft: 6}
	var mod ngramMod
	history := []int{1, 2, 3, 4, 5, 0, 1, 2}
	check := func(limit int, want ...int) {
		t.Helper()
		got := mod.draft(cfg, history, limit)
		if !slices.Equal(got, want) || cap(got) != len(got) {
			t.Fatalf("got %v cap %d, want %v", got, cap(got), want)
		}
	}
	// The first window is a valid key. A chain of five qualifies even
	// when the scheduler only has room to verify one proposal.
	check(1, 3)
	check(6, 3, 4, 5, 0, 1)
	// A newer occurrence overrides the old successor.
	history = append(history, 9, 8, 7, 1, 2)
	check(3, 9, 8, 7)
	// A hash hit without an exact match cannot supply a token.
	mod.next[ngramHash([]int{1, 2})] = 3
	check(6)
}

func TestNgramModMinimum(t *testing.T) {
	history := []int{1, 2, 3, 4, 1, 2}
	cfg := NgramLookup{Mode: NgramMod, Size: 2, MinDraft: 4, Draft: 6}
	var mod ngramMod
	if got := mod.draft(cfg, history, 1); len(got) != 0 {
		t.Fatalf("short chain passed minimum: %v", got)
	}
	cfg.MinDraft = 3
	if got := mod.draft(cfg, history, 6); !slices.Equal(got, []int{3, 4, 1}) {
		t.Fatalf("chain: %v", got)
	}
	cfg.Draft = 2
	if got := mod.draft(cfg, history, 6); !slices.Equal(got, []int{3, 4}) {
		t.Fatalf("full draft: %v", got)
	}
	cfg.Draft = 0
	if got := mod.draft(cfg, history, 6); len(got) != 0 {
		t.Fatal(got)
	}
}

func TestNgramModRecovery(t *testing.T) {
	cfg := NgramLookup{Mode: NgramMod, Size: 1, Draft: 64, MinDraft: 48}
	history := []int{1, 1, 1}
	var mod ngramMod
	if got := mod.draft(cfg, history, 47); len(got) != 47 {
		t.Fatalf("bounded cycle: %v", got)
	}
	for range 4 {
		mod.observe(8, 1)
	}
	mod.observe(8, 2)
	for range 4 {
		mod.observe(8, 1)
	}
	if len(mod.next) == 0 {
		t.Fatal("healthy window did not reset the streak")
	}
	mod.observe(8, 0)
	if got := mod.draft(cfg, history, 47); len(got) != 0 {
		t.Fatal("low acceptance retained stale predictions")
	}
	history = append(history, 1)
	if got := mod.draft(cfg, history, 47); len(got) != 47 {
		t.Fatal("new history did not restore proposals")
	}
}

func TestNgramModIncremental(t *testing.T) {
	// Rebuild the latest-successor table from scratch by scanning backwards
	// for every step, independently of the rolling hash and cached positions.
	for _, n := range []int{1, 2, 7, 24, 128} {
		cfg := NgramLookup{Mode: NgramMod, Size: n, Draft: 32, MinDraft: 4}
		history := make([]int, 0, 600)
		var mod ngramMod
		for i := range 600 {
			token := i % 17
			if i%71 == 0 {
				token = i
			}
			history = append(history, token)
			if len(history) <= n || i%3 == 0 {
				continue
			}
			limit := i%19 + 1
			got := mod.draft(cfg, history, limit)
			key := slices.Clone(history[len(history)-n:])
			for len(key)-n < cfg.Draft {
				end := len(history) - 2
				for end >= n && !slices.Equal(key[len(key)-n:], history[end-n:end]) {
					end--
				}
				if end < n {
					break
				}
				key = append(key, history[end])
			}
			want := key[n:]
			if len(want) < cfg.MinDraft {
				want = nil
			}
			want = want[:min(len(want), limit)]
			if !slices.Equal(got, want) {
				t.Fatalf("size %d step %d: got %v, want %v", n, i, got, want)
			}
		}
	}
}

func BenchmarkNgramMod(b *testing.B) {
	cfg := NgramLookup{Mode: NgramMod, Size: 24, MinDraft: 48, Draft: 64}
	const prompt = 32768
	history := make([]int, prompt+256)
	for i := range history {
		history[i] = i % 257
	}
	b.Run("build", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			var mod ngramMod
			if got := mod.draft(cfg, history[:prompt+1], 47); len(got) != 47 {
				b.Fatal(got)
			}
		}
	})
	b.Run("chain", func(b *testing.B) {
		var mod ngramMod
		mod.draft(cfg, history, 47)
		b.ReportAllocs()
		for b.Loop() {
			if got := mod.draft(cfg, history, 47); len(got) != 47 {
				b.Fatal(got)
			}
		}
	})
}
