package gpu

import (
	"slices"
	"testing"
)

func TestNgramMapDraft(t *testing.T) {
	cfg := NgramLookup{Size: 2, Draft: 3, MinHits: 2, Mode: NgramMapK}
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
	cfg := NgramLookup{Size: 2, Draft: 3, MinHits: 1, Mode: NgramMapK}
	var idx ngramIndex
	history := []int{1, 2, 3, 4, 5, 6, 7, 1, 2}
	if got := idx.draft(cfg, history, 8, 3); got != nil {
		t.Fatalf("copied initial token: %v", got)
	}
	history = append(history, 1, 2, 9, 8, 7, 6, 1, 2)
	if got := idx.draft(cfg, history, 8, 3); !slices.Equal(got, []int{9, 8, 7}) {
		t.Fatalf("generated match %v", got)
	}
	idx.keys[ngramHash([]int{1, 2})] = 2
	if got := idx.draft(cfg, history, 8, 3); got != nil {
		t.Fatalf("hash collision produced %v", got)
	}
}

func BenchmarkNgramMapLookup(b *testing.B) {
	cfg := NgramLookup{Size: 12, Draft: 48, MinHits: 1, Mode: NgramMapK}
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

func TestNgramIndexGrowth(t *testing.T) {
	// Key zero is valid. Its first two occurrences precede table growth.
	history := []int{9, 0, 0, 7, 8, 0, 0, 5, 6}
	for i := range 4 * ngramSample {
		history = append(history, i+10)
	}
	prompt := len(history)
	history = append(history, 0, 0)
	cfg := NgramLookup{Size: 2, Draft: 2, MinHits: 2, Mode: NgramMapK}
	var idx ngramIndex
	if got := idx.draft(cfg, history, prompt, 2); !slices.Equal(got, []int{5, 6}) {
		t.Fatalf("lost repeated prompt key after growth: %v", got)
	}
	idx.observe(2, 1)
	if got := idx.draft(cfg, history, prompt, 2); !slices.Equal(got, []int{5}) {
		t.Fatalf("lost acceptance limit: %v", got)
	}
	history = append(history, 0, 0, 1, 2, 3, 0, 0)
	cfg.MinHits = 3
	if got := idx.draft(cfg, history, prompt, 2); !slices.Equal(got, []int{5}) {
		t.Fatalf("generated repeat displaced the prompt or reset its limit: %v", got)
	}
}

func TestNgramIndexSparseFeedback(t *testing.T) {
	cfg := NgramLookup{Size: 2, Draft: 2, MinHits: 1, Mode: NgramMapK}
	history := []int{0, 1, 2, 3, 4, 1, 2, 5, 6, 9, 1, 2}
	var idx ngramIndex
	if got := idx.draft(cfg, history, len(history)-1, 2); !slices.Equal(got, []int{5, 6}) {
		t.Fatal(got)
	}
	idx.observe(2, 2)
	if idx.repeats != nil || idx.limits != nil {
		t.Fatal("unneeded feedback allocated")
	}
	idx.observe(2, 0)
	if got := idx.draft(cfg, history, len(history)-1, 2); got != nil {
		t.Fatalf("rejected key returned %v", got)
	}
}

func TestNgramKeyCapacity(t *testing.T) {
	const n = 12
	history := make([]int, 131072)
	for i := range 512 {
		history[i] = i
	}
	last := len(history) - n
	if got := ngramKeyCapacity(history, n, last); got > 4096 {
		t.Fatalf("diverse prefix caused oversized reservation: %d", got)
	}
	for i := range history {
		history[i] = i
	}
	if got := ngramKeyCapacity(history, n, last); got != last {
		t.Fatalf("distinct keys: reserved %d, want %d", got, last)
	}
}

func BenchmarkNgramMapRepetition(b *testing.B) {
	cfg := NgramLookup{Size: 12, Draft: 48, MinHits: 1, Mode: NgramMapK}
	for _, prefix := range []int{0, 512} {
		name := "periodic"
		if prefix != 0 {
			name = "distinct-prefix"
		}
		b.Run(name, func(b *testing.B) {
			const prompt = 131072
			history := make([]int, prompt+256)
			for i := range history {
				if i < prefix {
					history[i] = i
				} else if prefix == 0 {
					history[i] = i % 64
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				var idx ngramIndex
				for end := prompt + 1; end <= len(history); end++ {
					if g := idx.draft(cfg, history[:end], prompt, 24); len(g) > 0 {
						idx.observe(len(g), len(g)/2)
					}
				}
			}
		})
	}
}

func TestNgramMapK4VSelection(t *testing.T) {
	for _, tc := range []struct {
		name   string
		values []int
		want   []int
	}{
		{"same", []int{3, 3}, []int{3, 8}},
		{"tie", []int{3, 4}, nil},
		{"most frequent beats newest", []int{3, 3, 4}, []int{3, 8}},
		{"second wins", []int{3, 4, 4}, []int{4, 8}},
		{"combined opposition", []int{3, 3, 3, 4, 5}, nil},
		{"fourth wins", []int{3, 4, 5, 6, 6, 6, 6, 6, 6}, []int{6, 8}},
		{"fifth is untracked", []int{3, 4, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var history []int
			for _, v := range tc.values {
				history = append(history, 0, 1, 2, v, 8)
			}
			history = append(history, 0, 1, 2)
			cfg := NgramLookup{Mode: NgramMapK4V, Size: 2, Draft: 2, MinHits: 1}
			var idx ngramIndex
			for range 3 {
				got := idx.draft(cfg, history, len(history)-1, 2)
				if !slices.Equal(got, tc.want) || cap(got) != len(got) {
					t.Fatalf("got %v, want %v", got, tc.want)
				}
			}
			if tc.name == "same" && idx.values != nil {
				t.Fatal("unanimous history allocated value table")
			}
		})
	}
}

func TestNgramMapK4VFeedback(t *testing.T) {
	cfg := NgramLookup{Mode: NgramMapK4V, Size: 2, Draft: 2, MinHits: 1}
	history := []int{0, 1, 2, 3, 4, 0, 1, 2}
	prompt := len(history) - 1
	var idx ngramIndex
	if got := idx.draft(cfg, history, prompt, 2); !slices.Equal(got, []int{3, 4}) {
		t.Fatal(got)
	}
	idx.observe(2, 0)
	if got := idx.draft(cfg, history, prompt, 2); got != nil {
		t.Fatalf("retried rejected value %v", got)
	}
	// A different continuation now has twice the support. Its full budget
	// must survive the other continuation's rejection.
	history = append(history, 0, 1, 2, 3, 5, 0, 1, 2, 3, 5, 0, 1, 2)
	if got := idx.draft(cfg, history, prompt, 2); !slices.Equal(got, []int{3, 5}) {
		t.Fatal(got)
	}
	idx.observe(2, 1)
	if got := idx.draft(cfg, history, prompt, 2); !slices.Equal(got, []int{3}) {
		t.Fatal(got)
	}
}
