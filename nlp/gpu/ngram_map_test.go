package gpu

import (
	"slices"
	"testing"
)

func TestNgramMapDraft(t *testing.T) {
	cfg := NgramLookup{Size: 2, Draft: 3, MinHits: 2, MapKeys: true}
	history := []int{0, 1, 2, 3, 4, 5, 0, 1, 2, 6, 7, 8, 0, 1, 2}
	prompt := len(history) - 1
	var idx ngramIndex
	check := func(limit int, want ...int) {
		t.Helper()
		got := idx.draft(cfg, history, prompt, limit)
		if !slices.Equal(got, want) || cap(got) != len(got) {
			t.Fatalf("got %v cap %d, want %v", got, cap(got), want)
		}
	}
	check(1, 6)
	idx.observe(1, 1)
	check(8, 6, 7, 8)
	idx.observe(3, 2)
	check(8, 6, 7)
	// A generated copy must not replace the prompt's continuation.
	history = append(history, 1, 2, 9, 10, 11, 0, 1, 2)
	check(8, 6, 7)
	idx.observe(2, 0)
	check(8)
	// An unrelated key is independent of the rejected one.
	history = append(history, 0, 1)
	cfg.MinHits = 1
	check(8, 2, 6, 7)
}

func TestNgramMapGeneratedAndCollision(t *testing.T) {
	cfg := NgramLookup{Size: 2, Draft: 3, MinHits: 1, MapKeys: true}
	var idx ngramIndex
	history := []int{1, 2, 3, 4, 5, 6, 7, 1, 2}
	if got := idx.draft(cfg, history, 8, 3); got != nil {
		t.Fatalf("copied initial token: %v", got)
	}
	history = append(history, 1, 2, 9, 8, 7, 6, 1, 2)
	if got := idx.draft(cfg, history, 8, 3); !slices.Equal(got, []int{9, 8, 7}) {
		t.Fatalf("generated match %v", got)
	}
	idx.keys[ngramHash([]int{1, 2})] = ngramMatch{start: 2, hits: 1, limit: 3}
	if got := idx.draft(cfg, history, 8, 3); got != nil {
		t.Fatalf("hash collision produced %v", got)
	}
}

func BenchmarkNgramMapLookup(b *testing.B) {
	cfg := NgramLookup{Size: 12, Draft: 48, MinHits: 1, MapKeys: true}
	const prompt = 32768
	history := make([]int, prompt+256)
	for i := range history {
		history[i] = i
	}
	for _, mode := range []string{"scan", "index"} {
		b.Run(mode, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var idx ngramIndex
				for end := prompt + 1; end <= len(history); end++ {
					var draft []int
					if mode == "scan" {
						draft = cfg.simpleDraft(history[:end], 24)
					} else {
						draft = idx.draft(cfg, history[:end], prompt, 24)
					}
					if len(draft) != 0 {
						b.Fatal(draft)
					}
				}
			}
		})
	}
}
