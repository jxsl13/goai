package nlp

import (
	"encoding/binary"
	"fmt"
	"sort"
	"strings"
	"sync"
)

// GrammarGuide implements grammar-constrained decoding at CONTEXT-FREE level (§T575, the
// llama.cpp GBNF class): a grammar written in a GBNF subset is compiled to a pushdown
// automaton over the token vocabulary, and during generation the next-token logits are
// MASKED so only tokens whose characters keep at least one parse stack alive are allowed.
// After a token is chosen the automaton is ADVANCED by consuming its characters. Generation
// may stop (EOS) only when some stack has fully consumed the root rule. By construction
// every produced string is in the grammar's language.
//
// This is strictly more expressive than RegexGuide (§R111): a context-free grammar can
// enforce NESTED structure — JSON objects inside arrays inside objects, balanced brackets —
// which no finite-state machine can (pumping lemma). Use RegexGuide for flat patterns
// (dates, identifiers, enums); use GrammarGuide when the output must recurse. For JSON
// outputs conforming to a schema, JSONSchemaToGrammar compiles the schema to a grammar
// for this guide.
//
// The automaton state is a SET of parse stacks (the standard nondeterministic PDA
// construction, as in llama.cpp's llama_grammar): each stack records where in which rule
// alternates parsing stands. States are interned to small integer ids. Tokens
// reuse rune transitions while building the state's vocabulary mask, so shared
// prefixes expand parse stacks once. Later visits reuse the compact mask.
//
// Supported GBNF subset: `name ::= ...` rules with alternation `|`, sequencing, grouping
// `( ... )`, repetition `* + ?`, string literals `"..."` (escapes \" \\ \n \r \t \xHH
// \uXXXX), character classes `[a-z0-9]` / negated `[^"\\]` (same escapes), rule
// references, and `#` line comments. Generation starts at the rule named "root".
// Left-recursive grammars are rejected at compile time (a left-recursive rule would make
// the expansion step loop forever; rewrite with repetition instead).
type GrammarGuide struct {
	alts         [][]gElem // every alternate of every rule, flattened
	ruleAlts     [][]int   // rule id → indices into alts
	vocab        []string  // token id → its character string
	initialVocab []string  // token pieces at the start of generated text, when different
	trie         *tokenTrie
	states       []*gramState
	intern       map[string]int
	masks        *grammarMasks
}

// gElem is one grammar element in an alternate's sequence: a character class
// (rule < 0) or a reference to another rule (rule >= 0).
type gElem struct {
	ranges []runeRange
	neg    bool
	rule   int
}

type runeRange struct{ lo, hi rune }

func (e gElem) matches(r rune) bool {
	in := false
	for _, rr := range e.ranges {
		if rr.lo <= r && r <= rr.hi {
			in = true
			break
		}
	}
	return in != e.neg
}

// gPos is a position inside one alternate: the element at alts[alt][idx] is next to match.
type gPos struct{ alt, idx int32 }

// gStack is one parse stack, bottom to top; the TOP (last) position is matched next.
type gStack []gPos

// gramState is one interned automaton state: the set of resting parse stacks (each empty
// or with a character class on top), whether any stack is empty (accepting), and the
// lazily-built vocabulary mask and rune transitions.
type gramState struct {
	stacks    []gStack
	accept    bool
	initialOf int // ordinary state ID plus one for a first-token state
	mask      []uint32
	runeNext  map[rune]int // also memoizes rejected runes
	key       string
}

// NewJSONObjectGuide builds a grammar for one JSON object. The object can
// contain nested objects, arrays, numbers, strings and JSON literals.
func NewJSONObjectGuide(vocab []string) (*GrammarGuide, error) {
	const space = `sp ::= [ \t\n\r]*
`
	return NewGrammarGuide("root ::= sp json-object sp\n"+jsonValueRules+space, vocab)
}

// NewGrammarGuide compiles a GBNF grammar into a guide over vocab (token id → the token's
// character string). The grammar must define a rule named "root"; the guide enforces that
// the ENTIRE generated string derives from it. Returns an error for syntax errors,
// references to undefined rules, and left-recursive grammars.
// Keep vocab unchanged once a guide uses it: guides over the same slice share
// one token index.
func NewGrammarGuide(grammar string, vocab []string) (*GrammarGuide, error) {
	g := &GrammarGuide{vocab: vocab, intern: map[string]int{}, masks: &grammarMasks{}}
	root, err := g.parseGBNF(grammar)
	if err != nil {
		return nil, fmt.Errorf("nlp: GrammarGuide: %w", err)
	}
	if err := g.checkLeftRecursion(); err != nil {
		return nil, fmt.Errorf("nlp: GrammarGuide: %w", err)
	}
	// normalize: rule 0 is root (parseGBNF guarantees root exists and returns its id).
	if root != 0 {
		g.ruleAlts[0], g.ruleAlts[root] = g.ruleAlts[root], g.ruleAlts[0]
		for i := range g.alts {
			for j := range g.alts[i] {
				switch g.alts[i][j].rule {
				case 0:
					g.alts[i][j].rule = root
				case root:
					g.alts[i][j].rule = 0
				}
			}
		}
	}
	return g, nil
}

// WithInitialVocabulary returns a guide whose first generated token uses
// initial instead of the ordinary vocabulary. This supports tokenizers
// that strip a leading space only at the beginning of decoded text.
// Both slices must use the same token IDs and remain immutable.
// SamplerAfter applies this vocabulary to the first token following the
// supplied text prefix.
func (g *GrammarGuide) WithInitialVocabulary(initial []string) (*GrammarGuide, error) {
	if len(initial) != len(g.vocab) {
		return nil, fmt.Errorf("nlp: initial grammar vocabulary has %d IDs, want %d", len(initial), len(g.vocab))
	}
	guide := g.newSession()
	guide.initialVocab = initial
	guide.masks = &grammarMasks{}
	return guide, nil
}

// Start returns the guide's initial automaton state id.
func (g *GrammarGuide) Start() int { return g.startAfter("") }

func (g *GrammarGuide) startAfter(prefix string) int {
	var out []gStack
	seen := map[string]bool{}
	for _, alt := range g.ruleAlts[0] {
		if len(g.alts[alt]) == 0 { // an empty root alternate: accepting from the start
			g.expand(gStack{}, &out, seen, 0)
		} else {
			g.expand(gStack{{int32(alt), 0}}, &out, seen, 0)
		}
	}
	state := g.internStacks(out)
	if state >= 0 {
		state = g.advanceToken(state, prefix)
	}
	if state < 0 || g.initialVocab == nil {
		return state
	}
	// A repeated grammar can return to the same stacks after emitting a
	// token. Intern the initial mask separately. Ordinary keys end in ';'.
	s := g.states[state]
	key := s.key + "i"
	if id, ok := g.intern[key]; ok {
		return id
	}
	id := len(g.states)
	g.states = append(g.states, &gramState{stacks: s.stacks, accept: s.accept, initialOf: state + 1, key: key})
	g.intern[key] = id
	return id
}

// Accepting reports whether state is an accepting state — the root rule is fully derived
// and generation may terminate (EOS) here, and only here.
func (g *GrammarGuide) Accepting(state int) bool {
	if state < 0 || state >= len(g.states) {
		return false
	}
	return g.states[state].accept
}

// Allowed reports whether the token with the given id is valid from state (every one of
// its characters keeps at least one parse stack alive). A dead state (-1) allows nothing.
func (g *GrammarGuide) Allowed(state, token int) bool {
	return g.Advance(state, token) >= 0
}

// Advance consumes the token's characters from state and returns the resulting state id,
// or -1 if the token is invalid (kills every parse stack).
func (g *GrammarGuide) Advance(state, token int) int {
	if state < 0 || state >= len(g.states) || token < 0 || token >= len(g.vocab) {
		return -1
	}
	if ordinary := g.states[state].initialOf; ordinary != 0 {
		return g.advanceToken(ordinary-1, g.initialVocab[token])
	}
	return g.advanceToken(state, g.vocab[token])
}

func (g *GrammarGuide) advanceToken(state int, token string) int {
	for _, r := range token {
		state = g.advanceRune(state, r)
		if state < 0 {
			break
		}
	}
	return state
}

func (g *GrammarGuide) allowedMask(state int) []uint32 {
	if state < 0 || state >= len(g.states) {
		return nil
	}
	s := g.states[state]
	if s.mask == nil {
		s.mask = g.masks.load(s.key, func() []uint32 {
			if s.initialOf != 0 {
				return vocabTrie(g.initialVocab).mask(s.initialOf-1, g.advanceRune)
			}
			if g.trie == nil {
				g.trie = vocabTrie(g.vocab)
			}
			return g.trie.mask(state, g.advanceRune)
		})
	}
	return s.mask
}

// GrammarMaskBytes is the most memory one [GrammarGuide] retains for the token
// masks its samplers share. States beyond it are masked per sampler.
const GrammarMaskBytes = 4 << 20

// Each sampler owns its state graph. The cache shares immutable token masks
// for equivalent parse stacks and bounds the retained key and mask bytes.
// Samplers that need the same missing mask at once build it only once.
type grammarMasks struct {
	mu       sync.Mutex
	entries  map[string][]uint32
	building map[string]func() []uint32
	bytes    int
}

func (m *grammarMasks) load(key string, build func() []uint32) []uint32 {
	m.mu.Lock()
	if mask := m.entries[key]; mask != nil {
		m.mu.Unlock()
		return mask
	}
	shared := m.building[key]
	if shared == nil {
		if m.building == nil {
			m.building = make(map[string]func() []uint32)
		}
		shared = sync.OnceValue(func() []uint32 {
			mask := build()
			m.keep(key, mask)
			return mask
		})
		m.building[key] = shared
	}
	m.mu.Unlock()
	return shared()
}

// keep ends a build and retains its mask within the byte limit.
func (m *grammarMasks) keep(key string, mask []uint32) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.building, key)
	if size := len(mask)*4 + len(key); size <= GrammarMaskBytes-m.bytes {
		if m.entries == nil {
			m.entries = make(map[string][]uint32)
		}
		m.entries[key] = mask
		m.bytes += size
	}
}

func (g *GrammarGuide) advanceRune(state int, r rune) int {
	s := g.states[state]
	next, ok := s.runeNext[r]
	if ok {
		return next
	}
	next = g.internStacks(g.consume(s.stacks, r))
	if s.runeNext == nil {
		s.runeNext = make(map[rune]int)
	}
	s.runeNext[r] = next
	return next
}

func (g *GrammarGuide) tokenCount() int { return len(g.vocab) }

// MaskLogits sets the logit of every token disallowed from state to −Inf, in place, and
// returns whether EOS (ending generation) is allowed — i.e. whether state is accepting.
// eosID, if in range, is force-allowed exactly when the state is accepting (and masked out
// otherwise). A dead state masks everything. logits must be vocab-sized.
func (g *GrammarGuide) MaskLogits(state int, logits []float64, eosID int) (eosAllowed bool) {
	return maskGuideLogits(g.allowedMask(state), logits, len(g.vocab), eosID, g.Accepting(state))
}

// Sampler wraps inner into a TokenSampler that enforces the grammar during generation,
// exactly like RegexGuide.Sampler (§T439): each draw masks disallowed tokens to −Inf from
// the current automaton state, lets inner pick, and advances by the picked token. eosID
// (−1 for none) is only ever allowed in accepting states. The wrapper is stateful: use a
// fresh Sampler per generated sequence.
// Samplers created from the same guide have independent parser state and share
// read-only token masks. They can run concurrently with separate inner samplers.
//
// As with RegexGuide.Sampler, pass [WithEOS] to Generate to have eosID end the loop
// (the sampler implements [StopTokener]); without it the loop runs the full maxNew
// and EOSEmitted ([EOSReporter]) reports the post-EOS filler tail (§B76).
func (g *GrammarGuide) Sampler(inner TokenSampler, eosID int) TokenSampler {
	session := g.newSession()
	return &guidedSampler{g: session, inner: inner, eos: eosID, state: session.Start()}
}

func (g *GrammarGuide) newSession() *GrammarGuide {
	return &GrammarGuide{
		alts: g.alts, ruleAlts: g.ruleAlts, vocab: g.vocab, initialVocab: g.initialVocab, trie: g.trie,
		intern: make(map[string]int), masks: g.masks,
	}
}

// SamplerAfter is [GrammarGuide.Sampler] for a generation that continues
// prefix, text already in the prompt that the grammar must also cover: the
// constraint starts in the state after it, as llama-server feeds an assistant
// prefill to its grammar. It errors when the grammar does not allow prefix.
func (g *GrammarGuide) SamplerAfter(inner TokenSampler, eosID int, prefix string) (TokenSampler, error) {
	session := g.newSession()
	state := session.startAfter(prefix)
	if state < 0 {
		return nil, fmt.Errorf("nlp: GrammarGuide.SamplerAfter: the grammar does not allow the prefix %q", prefix)
	}
	return &guidedSampler{g: session, inner: inner, eos: eosID, state: state}, nil
}

// consume advances every resting stack by one rune and returns the new resting stack set
// (deduplicated). Empty result means the rune is invalid from this state.
func (g *GrammarGuide) consume(stacks []gStack, r rune) []gStack {
	var out []gStack
	seen := map[string]bool{}
	for _, st := range stacks {
		if len(st) == 0 {
			continue // fully matched stacks cannot consume more input
		}
		top := st[len(st)-1]
		elem := g.alts[top.alt][top.idx]
		if !elem.matches(r) { // resting stacks always have a char class on top
			continue
		}
		next := append(gStack(nil), st[:len(st)-1]...)
		if int(top.idx)+1 < len(g.alts[top.alt]) {
			next = append(next, gPos{top.alt, top.idx + 1})
		}
		g.expand(next, &out, seen, 0)
	}
	return out
}

// expand rewrites st into resting form — empty, or a character class on top — by
// replacing top rule references with each of their alternates (the nondeterministic PDA
// expansion). Results are appended to out, deduplicated via seen. Left recursion is
// rejected at compile time, so the recursion terminates; depth is a defensive cap.
func (g *GrammarGuide) expand(st gStack, out *[]gStack, seen map[string]bool, depth int) {
	if depth > 4096 {
		return // defensive: drop pathological expansions rather than recurse forever
	}
	if len(st) == 0 {
		if !seen[""] {
			seen[""] = true
			*out = append(*out, gStack{})
		}
		return
	}
	top := st[len(st)-1]
	elem := g.alts[top.alt][top.idx]
	if elem.rule < 0 { // character class: resting
		key := stackKey(st)
		if !seen[key] {
			seen[key] = true
			*out = append(*out, st)
		}
		return
	}
	base := append(gStack(nil), st[:len(st)-1]...)
	if int(top.idx)+1 < len(g.alts[top.alt]) {
		base = append(base, gPos{top.alt, top.idx + 1})
	}
	for _, alt := range g.ruleAlts[elem.rule] {
		if len(g.alts[alt]) == 0 {
			g.expand(append(gStack(nil), base...), out, seen, depth+1)
		} else {
			g.expand(append(append(gStack(nil), base...), gPos{int32(alt), 0}), out, seen, depth+1)
		}
	}
}

// internStacks interns a resting stack set to a stable state id (-1 when empty = dead).
func (g *GrammarGuide) internStacks(stacks []gStack) int {
	if len(stacks) == 0 {
		return -1
	}
	keys := make([]string, len(stacks))
	order := make([]int, len(stacks))
	//perfscan:ignore PS3065 stackKey build in grammar-compile internStacks, one-time
	for i, st := range stacks {
		keys[i] = stackKey(st)
		order[i] = i
	}
	//perfscan:ignore PS3002,PS6009 sort closure in grammar compilation, one-time build
	sort.Slice(order, func(a, b int) bool { return keys[order[a]] < keys[order[b]] })
	var sb strings.Builder
	sorted := make([]gStack, len(stacks))
	accept := false
	//perfscan:ignore PS2002 resource-only loop in grammar compile, one-time
	for i, o := range order {
		sorted[i] = stacks[o]
		sb.WriteString(keys[o])
		sb.WriteByte(';')
		if len(stacks[o]) == 0 {
			accept = true
		}
	}
	key := sb.String()
	if id, ok := g.intern[key]; ok {
		return id
	}
	id := len(g.states)
	g.states = append(g.states, &gramState{stacks: sorted, accept: accept, key: key})
	g.intern[key] = id
	return id
}

// stackKey encodes a stack as varints behind its length, so a key is
// self-delimiting and a state key of joined stacks is unambiguous.
func stackKey(st gStack) string {
	b := make([]byte, 0, 1+len(st)*4)
	b = binary.AppendUvarint(b, uint64(len(st)))
	for _, p := range st {
		b = binary.AppendUvarint(b, uint64(p.alt))
		b = binary.AppendUvarint(b, uint64(p.idx))
	}
	return string(b)
}

// checkLeftRecursion rejects grammars where a rule can re-enter itself without consuming
// input (direct or via nullable prefixes) — those would loop the expansion step forever.
func (g *GrammarGuide) checkLeftRecursion() error {
	nullable := g.nullableRules()
	// first[r] = rules reachable at the leftmost position of r, skipping nullable refs.
	first := make([][]int, len(g.ruleAlts))
	//perfscan:ignore PS3034 checkLeftRecursion grammar validation, one-time
	for r, alts := range g.ruleAlts {
		set := map[int]bool{}
		for _, a := range alts {
			for _, e := range g.alts[a] {
				if e.rule < 0 {
					break // a char class consumes input: nothing further is leftmost
				}
				set[e.rule] = true
				if !nullable[e.rule] {
					break
				}
			}
		}
		for k := range set {
			first[r] = append(first[r], k)
		}
	}
	// cycle detection over the first-graph.
	state := make([]int, len(g.ruleAlts)) // 0 unvisited, 1 in progress, 2 done
	var visit func(r int) bool
	visit = func(r int) bool {
		if state[r] == 1 {
			return false
		}
		if state[r] == 2 {
			return true
		}
		state[r] = 1
		for _, n := range first[r] {
			if !visit(n) {
				return false
			}
		}
		state[r] = 2
		return true
	}
	for r := range g.ruleAlts {
		if !visit(r) {
			return fmt.Errorf("grammar is left-recursive (rule cycle without consuming input); rewrite with repetition")
		}
	}
	return nil
}

// nullableRules computes which rules can derive the empty string (fixpoint iteration).
func (g *GrammarGuide) nullableRules() []bool {
	nullable := make([]bool, len(g.ruleAlts))
	for changed := true; changed; {
		changed = false
		//perfscan:ignore PS3034,PS3067 nullableRules fixpoint, one-time grammar build
		for r, alts := range g.ruleAlts {
			if nullable[r] {
				continue
			}
			for _, a := range alts {
				all := true
				for _, e := range g.alts[a] {
					if e.rule < 0 || !nullable[e.rule] {
						all = false
						break
					}
				}
				if all {
					nullable[r] = true
					changed = true
					break
				}
			}
		}
	}
	return nullable
}
