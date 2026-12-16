package nlp

import (
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
)

// bruteMask is the per-token mask the trie replaces: walk every token's
// runes from state.
func bruteMask(state int, vocab []string, advance func(int, string) int) []uint32 {
	mask := make([]uint32, (len(vocab)+31)/32)
	for id, token := range vocab {
		if advance(state, token) >= 0 {
			mask[id/32] |= 1 << (id % 32)
		}
	}
	return mask
}

// trieTestVocab mixes shared prefixes, duplicates, the empty token, a
// token that is a prefix of others, multi-byte runes and invalid UTF-8,
// which `for range` decodes to U+FFFD exactly like the trie.
func trieTestVocab(r *rand.Rand) []string {
	vocab := []string{"", "{", "{\"", "\"", "\"a", "\"ab", "\"ab\"", "a", "ab", "abc", "ab", " ", "  ", "\n", "1", "12", "-3.5",
		"true", "tru", "false", "null", ",", ":", "}", "]", "[", "é", "ü\"", "\xff", "a\xfe", "\x00", "\\", "\\n", "\\u00"}
	alphabet := []rune("ab\"{}[],: 0123456789.-etrunlfsé\\\xff")
	for range 300 {
		n := 1 + r.IntN(5)
		b := make([]rune, n)
		for i := range b {
			b[i] = alphabet[r.IntN(len(alphabet))]
		}
		vocab = append(vocab, string(b))
	}
	return vocab
}

// TestTokenTrieMaskMatchesPerTokenWalk compares trie masks with the
// per-token walk for every state reached along random paths, for the
// JSON grammar and a regular expression.
func TestTokenTrieMaskMatchesPerTokenWalk(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	vocab := trieTestVocab(r)
	grammar, err := NewJSONObjectGuide(vocab)
	if err != nil {
		t.Fatal(err)
	}
	regex, err := NewRegexGuide(`\{"[a-z]{1,4}": (-?[0-9]+(\.[0-9]+)?|"[abé\x{FFFD}]*"|true|null)\}`, vocab)
	if err != nil {
		t.Fatal(err)
	}
	// Every state of this loop allows exactly the runes é and U+FFFD (the
	// decoding of invalid UTF-8), so walking bytes instead of runes differs.
	runes, err := NewRegexGuide(`(é|\x{FFFD}|a)*`, vocab)
	if err != nil {
		t.Fatal(err)
	}
	type guide struct {
		name    string
		start   int
		mask    func(int) []uint32
		advance func(int, string) int
		step    func(int, int) int
	}
	guides := []guide{
		{"grammar", grammar.Start(), grammar.allowedMask, grammar.advanceToken, grammar.Advance},
		{"runes", runes.Start(), runes.allowedMask, runes.advanceToken, func(s, id int) int { return runes.advanceToken(s, vocab[id]) }},
		{"regex", regex.Start(), regex.allowedMask, regex.advanceToken, func(s, id int) int { return regex.advanceToken(s, vocab[id]) }},
	}
	for _, g := range guides {
		checked, allowedTotal := 0, 0
		for path := range 40 {
			state := g.start
			for depth := 0; depth < 30 && state >= 0; depth++ {
				got := g.mask(state)
				want := bruteMask(state, vocab, g.advance)
				if !slices.Equal(got, want) {
					t.Fatalf("%s path %d depth %d state %d: trie mask differs from the per-token walk", g.name, path, depth, state)
				}
				checked++
				var allowed []int
				for id := range vocab {
					if want[id/32]&(1<<(id%32)) != 0 {
						allowed = append(allowed, id)
					}
				}
				allowedTotal += len(allowed)
				if len(allowed) == 0 {
					break
				}
				state = g.step(state, allowed[r.IntN(len(allowed))])
			}
		}
		// Guard against a vacuous sweep: the paths must reach many states
		// that allow a nontrivial subset of the vocabulary.
		if checked < 30 || allowedTotal < checked*2 {
			t.Fatalf("%s: only %d states with %d allowed tokens checked", g.name, checked, allowedTotal)
		}
	}
}

func TestTokenTrieSharedPerVocabulary(t *testing.T) {
	a := []string{"a", "ab", "b"}
	b := []string{"a", "ab", "b"}
	if vocabTrie(a) != vocabTrie(a) {
		t.Fatal("the same vocabulary built two tries")
	}
	if vocabTrie(a) == vocabTrie(b) {
		t.Fatal("distinct vocabulary slices share a trie")
	}
	if vocabTrie(a[:2]) == vocabTrie(a) {
		t.Fatal("a shorter view of the vocabulary shares the full trie")
	}
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
}

func TestTokenTrieConcurrentBuild(t *testing.T) {
	vocab := []string{"a", "ab", "a\xff", "a\xff\xfe", "a��", "a�", "aé"}
	results := make(chan *tokenTrie, 16)
	for range cap(results) {
		go func() { results <- vocabTrie(vocab) }()
	}
	first := <-results
	for i := 1; i < cap(results); i++ {
		if <-results != first {
			t.Fatal("multiple indexes built for one vocabulary")
		}
	}
	mask := first.mask(0, func(s int, r rune) int {
		if r == 'a' || r == '�' && s == 1 {
			return s + 1
		}
		return -1
	})
	if !slices.Equal(mask, []uint32{1<<0 | 1<<2 | 1<<5}) {
		t.Fatalf("unexpected mask %b", mask)
	}
}
