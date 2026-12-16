package nlp

import (
	"slices"
	"sync"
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
	edges     []trieEdge
	idStart   []int32
	ids       []int32
}

type trieEdge struct {
	r     rune
	child int32
}

func newTokenTrie(vocab []string) *tokenTrie {
	// Build with per-node maps, then flatten depth first.
	type node struct {
		next map[rune]int32
		ids  []int32
	}
	nodes := []node{{}}
	for id, token := range vocab {
		at := int32(0)
		for _, r := range token {
			child, ok := nodes[at].next[r]
			if !ok {
				child = int32(len(nodes))
				nodes = append(nodes, node{})
				if nodes[at].next == nil {
					nodes[at].next = make(map[rune]int32, 1)
				}
				nodes[at].next[r] = child
			}
			at = child
		}
		nodes[at].ids = append(nodes[at].ids, int32(id))
	}
	t := &tokenTrie{
		vocab:     len(vocab),
		edgeStart: make([]int32, 0, len(nodes)+1),
		edges:     make([]trieEdge, 0, len(nodes)-1),
		idStart:   make([]int32, 0, len(nodes)+1),
		ids:       make([]int32, 0, len(vocab)),
	}
	// Renumber in breadth-first order so each node's edges are contiguous.
	order := []int32{0}
	index := make([]int32, len(nodes))
	for i := 0; i < len(order); i++ {
		n := nodes[order[i]]
		t.edgeStart = append(t.edgeStart, int32(len(t.edges)))
		t.idStart = append(t.idStart, int32(len(t.ids)))
		t.ids = append(t.ids, n.ids...)
		runes := make([]rune, 0, len(n.next))
		for r := range n.next {
			runes = append(runes, r)
		}
		slices.Sort(runes)
		for _, r := range runes {
			child := n.next[r]
			index[child] = int32(len(order))
			order = append(order, child)
			t.edges = append(t.edges, trieEdge{r: r, child: child})
		}
	}
	t.edgeStart = append(t.edgeStart, int32(len(t.edges)))
	t.idStart = append(t.idStart, int32(len(t.ids)))
	for i := range t.edges {
		t.edges[i].child = index[t.edges[i].child]
	}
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
		for _, e := range t.edges[t.edgeStart[f.node]:t.edgeStart[f.node+1]] {
			if next := step(f.state, e.r); next >= 0 {
				stack = append(stack, frame{e.child, next})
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
	entries map[trieKey]*tokenTrie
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
	defer vocabTries.Unlock()
	if t := vocabTries.entries[key]; t != nil {
		return t
	}
	if vocabTries.entries == nil {
		vocabTries.entries = make(map[trieKey]*tokenTrie)
	}
	for k := range vocabTries.entries {
		if k.first.Value() == nil {
			delete(vocabTries.entries, k)
		}
	}
	t := newTokenTrie(vocab)
	vocabTries.entries[key] = t
	return t
}
