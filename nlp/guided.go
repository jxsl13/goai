package nlp

import (
	"fmt"
	"math"
	"regexp/syntax"
	"slices"
	"sort"
	"strconv"
	"sync"
)

// RegexGuide implements regex/FSM-guided constrained decoding (Willard & Louf 2023, §R111, "Efficient
// Guided Generation for Large Language Models", arXiv:2307.09702 — the method behind Outlines). A
// regular expression is compiled to a finite-state machine; during generation the next-token logits
// are MASKED so only tokens whose characters keep the FSM in a live (non-dead) state are allowed, and
// after a token is chosen the FSM state is ADVANCED by consuming that token's characters. Sampling may
// stop (EOS) only when the FSM is in an ACCEPTING state. By construction every produced string is in
// the regular language — the output is guaranteed to match the regex.
//
// The FSM is the standard-library regexp NFA (regexp/syntax): each state is the ε-closed set of
// program counters. A new vocabulary mask reuses rune transitions across tokens with the same
// prefix. Later sampler visits reuse that mask.
//
// Empty-width assertions (^, $, \b) are treated permissively (as ε) — guided generation over the
// whole output rarely needs them, and the common structured-output patterns (character classes,
// literals, repetition, alternation) do not.
type RegexGuide struct {
	prog  *syntax.Prog
	vocab []string // token id → its character string
	trie  *tokenTrie
	start int

	mu     sync.Mutex
	states []*guideState // interned states, indexed by state id
	intern map[string]int
}

// guideState is one interned FSM state: the ε-closed resting program counters, whether it is
// accepting, and its lazily-built vocabulary mask and rune transitions.
type guideState struct {
	pcs      []uint32
	accept   bool
	mask     []uint32
	runeNext map[rune]int
}

// NewRegexGuide compiles pattern into a guide over vocab (token id → the token's character string).
// The pattern must match the entire generated string. Keep vocab unchanged once a guide
// uses it: guides over the same slice share one token index.
func NewRegexGuide(pattern string, vocab []string) (*RegexGuide, error) {
	re, err := syntax.Parse(pattern, syntax.Perl)
	if err != nil {
		return nil, fmt.Errorf("nlp: RegexGuide parse %q: %w", pattern, err)
	}
	prog, err := syntax.Compile(re.Simplify())
	if err != nil {
		return nil, fmt.Errorf("nlp: RegexGuide compile %q: %w", pattern, err)
	}
	g := &RegexGuide{prog: prog, vocab: vocab, intern: map[string]int{}}
	g.start = g.internClosure([]uint32{uint32(prog.Start)})
	return g, nil
}

// Start returns the guide's initial FSM state id.
func (g *RegexGuide) Start() int {
	return g.start
}

// Accepting reports whether state is a match/accept state — the only states from which generation may
// terminate (EOS).
func (g *RegexGuide) Accepting(state int) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	if state < 0 || state >= len(g.states) {
		return false
	}
	return g.states[state].accept
}

// Allowed reports whether the token with the given id is valid from state (every character has a live
// transition). A dead state (-1) allows nothing.
func (g *RegexGuide) Allowed(state, token int) bool {
	return g.Advance(state, token) >= 0
}

// Advance consumes the token's characters from state and returns the resulting state id, or -1 if the
// token is invalid (hits a dead state).
func (g *RegexGuide) Advance(state, token int) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	if state < 0 || state >= len(g.states) || token < 0 || token >= len(g.vocab) {
		return -1
	}
	return g.advanceToken(state, g.vocab[token])
}

func (g *RegexGuide) advanceToken(state int, token string) int {
	for _, r := range token {
		state = g.advanceRune(state, r)
		if state < 0 {
			break
		}
	}
	return state
}

func (g *RegexGuide) advanceRune(state int, r rune) int {
	s := g.states[state]
	next, ok := s.runeNext[r]
	if !ok {
		next = g.internClosure(g.consume(s.pcs, r))
		if s.runeNext == nil {
			s.runeNext = make(map[rune]int)
		}
		s.runeNext[r] = next
	}
	return next
}

func (g *RegexGuide) allowedMask(state int) []uint32 {
	g.mu.Lock()
	defer g.mu.Unlock()
	if state < 0 || state >= len(g.states) {
		return nil
	}
	s := g.states[state]
	if s.mask == nil {
		if g.trie == nil {
			g.trie = vocabTrie(g.vocab)
		}
		s.mask = g.trie.mask(state, g.advanceRune)
	}
	return s.mask
}

func maskGuideLogits(mask []uint32, logits []float64, vocab, eos int, accept bool) bool {
	for id := range logits {
		if id == eos {
			if !accept {
				logits[id] = math.Inf(-1)
			}
		} else if id >= vocab || len(mask) == 0 || mask[id/32]&(1<<(id%32)) == 0 {
			logits[id] = math.Inf(-1)
		}
	}
	return accept
}

// MaskLogits sets the logit of every token disallowed from state to −Inf, in place, and returns
// whether EOS (ending generation) is allowed — i.e. whether state is accepting. eosID, if in range, is
// force-allowed exactly when the state is accepting (and masked out otherwise). A dead state masks
// everything. logits must be vocab-sized.
func (g *RegexGuide) MaskLogits(state int, logits []float64, eosID int) (eosAllowed bool) {
	return maskGuideLogits(g.allowedMask(state), logits, len(g.vocab), eosID, g.Accepting(state))
}

// Sampler wraps inner into a TokenSampler that enforces the guide during generation
// (§T439): each draw masks the disallowed tokens to −Inf from the CURRENT FSM state
// (MaskLogits on a copy), lets inner pick, and advances the state by the picked
// token — so it plugs straight into any generation loop that takes a TokenSampler.
// eosID (−1 for none) is only ever allowed in accepting states; picking it stops
// advancing. The wrapper is stateful: use a fresh Sampler per generated sequence,
// and choose a pattern that always has a continuation (a dead end masks everything).
// Samplers created from the same guide can run concurrently with separate inner samplers.
//
// Pass [WithEOS] to the Generate call to have eosID actually END the loop: the
// returned sampler implements [StopTokener], so Generate honours it without the id
// being repeated. WITHOUT that option the loop still runs the full maxNew steps,
// and every token after the EOS comes from the frozen accepting state — call
// EOSEmitted ([EOSReporter]) on the sampler afterwards to detect that tail (§B76).
func (g *RegexGuide) Sampler(inner TokenSampler, eosID int) TokenSampler {
	return &guidedSampler{g: g, inner: inner, eos: eosID, state: g.Start()}
}

// tokenGuide is the mask-and-advance contract shared by RegexGuide (FSM) and
// GrammarGuide (PDA): both drive the same guidedSampler wrapper.
type tokenGuide interface {
	allowedMask(state int) []uint32
	Accepting(state int) bool
	tokenCount() int
	Advance(state, token int) int
	MaskLogits(state int, logits []float64, eosID int) bool
}

type guidedSampler struct {
	g          tokenGuide
	inner      TokenSampler
	eos, state int
	drewEOS    bool // sticky: set the first time eos is drawn
	masks      map[int][]uint32
	building   chan []uint32 // receives the current state's mask
}

// StopTokens reports the guide's eos id (none when it was built with eos < 0),
// implementing [StopTokener]. A Generate loop armed with [WithEOS] therefore stops
// on this sampler's own eos without the caller repeating the id — which is what
// keeps a guide that has reached an accepting state from drawing EOS and then
// emitting filler from the frozen FSM state for the rest of maxNew (§B76).
func (s *guidedSampler) StopTokens() []int {
	if s.eos < 0 {
		return nil
	}
	return []int{s.eos}
}

// EOSEmitted reports whether this sampler has drawn its eos id, implementing
// [EOSReporter]. It stays true once set. A caller that does NOT pass [WithEOS] —
// and so still receives the full maxNew tokens — can check it after Generate to
// detect that the tail is post-EOS filler rather than guided output.
func (s *guidedSampler) EOSEmitted() bool { return s.drewEOS }

func (g *RegexGuide) tokenCount() int { return len(g.vocab) }

// GuidedBase exposes the sampler used after masking. Device callers must
// establish that the base's sampling policy can run on their backend.
func (s *guidedSampler) GuidedBase() TokenSampler { return s.inner }

// PrepareGuidedMask starts building the current state's mask on another
// goroutine, so a caller can run the model meanwhile. The sampler's other
// methods wait for it. It does nothing when the mask is ready or when the
// guide is shared with other samplers, as a [RegexGuide] is.
func (s *guidedSampler) PrepareGuidedMask() {
	if _, private := s.g.(*GrammarGuide); !private || s.building != nil || s.masks[s.state] != nil {
		return
	}
	done := make(chan []uint32, 1)
	s.building = done
	go func() { done <- s.buildMask(s.state) }()
}

// settle finishes a mask that PrepareGuidedMask started. The guide's state
// graph and the sampler belong to the builder until then.
func (s *guidedSampler) settle() {
	if s.building != nil {
		s.keepMask(<-s.building)
		s.building = nil
	}
}

func (s *guidedSampler) keepMask(mask []uint32) {
	if s.masks == nil {
		s.masks = make(map[int][]uint32)
	}
	s.masks[s.state] = mask
}

// GuidedMask returns a read-only allowed-token bitset for the current state.
func (s *guidedSampler) GuidedMask() []uint32 {
	s.settle()
	mask, ok := s.masks[s.state]
	if !ok {
		mask = s.buildMask(s.state)
		s.keepMask(mask)
	}
	return mask
}

func (s *guidedSampler) buildMask(state int) []uint32 {
	n := s.g.tokenCount()
	mask := s.g.allowedMask(state)
	if len(mask) == 0 {
		mask = make([]uint32, (n+31)/32)
	}
	if s.eos >= 0 && s.eos < n {
		word, bit := s.eos/32, uint32(1<<(s.eos%32))
		if s.g.Accepting(state) != (mask[word]&bit != 0) {
			mask = slices.Clone(mask)
			mask[word] ^= bit
		}
	}
	return mask
}

// AcceptGuidedToken advances the guide after a device-side masked draw.
func (s *guidedSampler) AcceptGuidedToken(id int) { s.advance(id) }

// CanProbeGuidedToken reports whether testing a single greedy candidate can
// avoid building the current state's device mask.
func (s *guidedSampler) CanProbeGuidedToken(width int) bool {
	s.settle()
	return width == s.g.tokenCount() && s.masks[s.state] == nil
}

// TryAcceptGuidedToken advances only when the token is legal. EOS may finish
// an accepting state even when its vocabulary text does not match the guide.
func (s *guidedSampler) TryAcceptGuidedToken(id int) bool {
	s.settle()
	if uint(id) >= uint(s.g.tokenCount()) {
		return false
	}
	if id == s.eos {
		if !s.g.Accepting(s.state) {
			return false
		}
		s.drewEOS = true
		return true
	}
	next := s.g.Advance(s.state, id)
	if next < 0 {
		return false
	}
	s.state = next
	return true
}

func (s *guidedSampler) masked(logits []float64) []float64 {
	s.settle()
	out := append([]float64(nil), logits...)
	s.g.MaskLogits(s.state, out, s.eos)
	return out
}

func (s *guidedSampler) advance(tok int) {
	s.settle()
	if tok != s.eos {
		s.state = s.g.Advance(s.state, tok)
		return
	}
	// EOS: the FSM state deliberately stops advancing (it is only reachable from an
	// accepting state). Record it, so the freeze is reportable via EOSEmitted and
	// stoppable via StopTokens instead of silently producing filler (§B76).
	s.drewEOS = true
}

func (s *guidedSampler) Sample(logits []float64) int {
	tok := s.inner.Sample(s.masked(logits))
	s.advance(tok)
	return tok
}

func (s *guidedSampler) SampleWithHistory(logits []float64, history []int) int {
	tok := s.inner.SampleWithHistory(s.masked(logits), history)
	s.advance(tok)
	return tok
}

// consume returns the raw PCs reached by one rune. The caller follows epsilon transitions when interning.
func (g *RegexGuide) consume(resting []uint32, r rune) []uint32 {
	var raw []uint32
	for _, pc := range resting {
		inst := &g.prog.Inst[pc]
		switch inst.Op {
		case syntax.InstRune, syntax.InstRune1:
			if inst.MatchRune(r) {
				raw = append(raw, inst.Out)
			}
		case syntax.InstRuneAny:
			raw = append(raw, inst.Out)
		case syntax.InstRuneAnyNotNL:
			if r != '\n' {
				raw = append(raw, inst.Out)
			}
		}
	}
	return raw
}

// closure ε-closes a raw PC set into its resting set (InstRune*/InstMatch), following Alt/Nop/Capture/
// EmptyWidth as ε. It does not record acceptance (see internClosure).
func (g *RegexGuide) closure(raw []uint32) []uint32 {
	seen := map[uint32]bool{}
	var stack, rest []uint32
	stack = append(stack, raw...)
	for len(stack) > 0 {
		pc := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[pc] {
			continue
		}
		seen[pc] = true
		inst := &g.prog.Inst[pc]
		switch inst.Op {
		case syntax.InstAlt, syntax.InstAltMatch:
			stack = append(stack, inst.Out, inst.Arg)
		case syntax.InstNop, syntax.InstCapture, syntax.InstEmptyWidth:
			stack = append(stack, inst.Out)
		case syntax.InstRune, syntax.InstRune1, syntax.InstRuneAny, syntax.InstRuneAnyNotNL, syntax.InstMatch:
			rest = append(rest, pc)
		case syntax.InstFail:
			// drop
		}
	}
	//perfscan:ignore PS3002,PS6009 sort of small memoized NFA state set; guided decode | small memoized closure set; cold-ish
	sort.Slice(rest, func(i, j int) bool { return rest[i] < rest[j] })
	return rest
}

// internClosure ε-closes raw, interns the resulting resting set to a stable state id, and records
// whether it is accepting (contains InstMatch).
func (g *RegexGuide) internClosure(raw []uint32) int {
	rest := g.closure(raw)
	if len(rest) == 0 {
		return -1
	}
	key := pcKey(rest)
	if id, ok := g.intern[key]; ok {
		return id
	}
	accept := false
	for _, pc := range rest {
		if g.prog.Inst[pc].Op == syntax.InstMatch {
			accept = true
			break
		}
	}
	id := len(g.states)
	g.states = append(g.states, &guideState{pcs: rest, accept: accept})
	g.intern[key] = id
	return id
}

// pcKey builds a stable map key from a sorted PC set.
func pcKey(pcs []uint32) string {
	b := make([]byte, 0, len(pcs)*4)
	for _, pc := range pcs {
		b = strconv.AppendUint(b, uint64(pc), 36)
		b = append(b, ',')
	}
	return string(b)
}
