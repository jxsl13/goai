package nlp

import (
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
	"weak"
)

// tokenTrie indexes a vocabulary by the runes of its token strings, as
// `for range` decodes them. Building a guide mask walks the trie once:
// tokens that share a prefix share its grammar steps, and a dead prefix
// prunes its whole subtree (llguidance's token-trie mask computation).
//
// Node i has the edges edges[edgeStart[i]:edgeStart[i+1]] and ends the
// tokens ids[idStart[i]:idStart[i+1]]. Node 0 is the root.
type tokenTrie struct {
	vocab     int
	edgeStart []int32
	edges     []rune
	idStart   []int32
	ids       []int32
}

func newTokenTrie(vocab []string) *tokenTrie {
	// Valid UTF-8 sorts in rune order. Normalize invalid bytes one at
	// a time, just as range does, without modifying the caller's slice.
	words := vocab
	copied := false
	ids := make([]int32, len(vocab))
	for i, word := range vocab {
		ids[i] = int32(i)
		if !utf8.ValidString(word) {
			if !copied {
				words = slices.Clone(vocab)
				copied = true
			}
			words[i] = string([]rune(word))
		}
	}
	slices.SortFunc(ids, func(a, b int32) int { return strings.Compare(words[a], words[b]) })

	t := &tokenTrie{
		vocab:     len(vocab),
		edgeStart: make([]int32, 0, len(vocab)+1),
		edges:     make([]rune, 0, len(vocab)),
		idStart:   make([]int32, 0, len(vocab)+1),
		ids:       make([]int32, 0, len(vocab)),
	}
	// A node spans a contiguous range of sorted tokens with a shared
	// prefix. Emit nodes breadth first so edge i leads to node i+1.
	type span struct{ lo, hi, prefix int }
	level := []span{{0, len(ids), 0}}
	var next []span
	for len(level) > 0 {
		for _, node := range level {
			t.edgeStart = append(t.edgeStart, int32(len(t.edges)))
			t.idStart = append(t.idStart, int32(len(t.ids)))
			i := node.lo
			for i < node.hi && len(words[ids[i]]) == node.prefix {
				t.ids = append(t.ids, ids[i])
				i++
			}
			for i < node.hi {
				start := i
				r, width := utf8.DecodeRuneInString(words[ids[i]][node.prefix:])
				i++
				for i < node.hi {
					if other, _ := utf8.DecodeRuneInString(words[ids[i]][node.prefix:]); other != r {
						break
					}
					i++
				}
				t.edges = append(t.edges, r)
				next = append(next, span{start, i, node.prefix + width})
			}
		}
		level, next = next, level[:0]
	}
	t.edgeStart = append(t.edgeStart, int32(len(t.edges)))
	t.idStart = append(t.idStart, int32(len(t.ids)))
	return t
}

// mask returns the bitset of tokens whose every rune has a live step from
// state. step returns -1 for a dead state.
func (t *tokenTrie) mask(state int, step func(int, rune) int) []uint32 {
	mask := make([]uint32, (t.vocab+31)/32)
	type frame struct {
		node  int32
		state int
	}
	stack := []frame{{0, state}}
	for len(stack) > 0 {
		f := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, id := range t.ids[t.idStart[f.node]:t.idStart[f.node+1]] {
			mask[id/32] |= 1 << (id % 32)
		}
		start := t.edgeStart[f.node]
		for i, r := range t.edges[start:t.edgeStart[f.node+1]] {
			if next := step(f.state, r); next >= 0 {
				stack = append(stack, frame{start + int32(i) + 1, next})
			}
		}
	}
	return mask
}

// vocabTries shares one trie per vocabulary slice. Servers compile a new
// guide for each request's grammar or schema over the same vocabulary; a
// weak key lets a dropped vocabulary's trie be collected with it.
var vocabTries struct {
	sync.Mutex
	entries map[trieKey]func() *tokenTrie
}

type trieKey struct {
	first weak.Pointer[string]
	n     int
}

func vocabTrie(vocab []string) *tokenTrie {
	if len(vocab) == 0 {
		return newTokenTrie(nil)
	}
	key := trieKey{weak.Make(&vocab[0]), len(vocab)}
	vocabTries.Lock()
	get := vocabTries.entries[key]
	if get == nil {
		if vocabTries.entries == nil {
			vocabTries.entries = make(map[trieKey]func() *tokenTrie)
		}
		for k := range vocabTries.entries {
			if k.first.Value() == nil {
				delete(vocabTries.entries, k)
			}
		}
		// OnceValue releases its closure after construction, so the cache
		// does not retain the vocabulary. Other models can build in parallel.
		get = sync.OnceValue(func() *tokenTrie { return newTokenTrie(vocab) })
		vocabTries.entries[key] = get
	}
	vocabTries.Unlock()
	return get()
}
