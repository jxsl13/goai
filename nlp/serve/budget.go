package serve

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

type budgetState int

const (
	budgetIdle     budgetState = iota // waiting for a start tag
	budgetCounting                    // inside a thinking block
	budgetWaitUTF8                    // budget spent, finishing a character
	budgetForcing                     // writing the message and end tag
	budgetDone                        // passthrough until a new start tag
)

// tokenMatcher reports when the tokens seen so far end with one of its
// sequences, then starts over, like llama.cpp's reasoning budget matcher.
type tokenMatcher struct {
	seqs   [][]int
	recent []int
}

func newTokenMatcher(seqs ...[]int) tokenMatcher {
	var m tokenMatcher
	for _, s := range seqs {
		if len(s) > 0 && !slices.ContainsFunc(m.seqs, func(o []int) bool { return slices.Equal(o, s) }) {
			m.seqs = append(m.seqs, s)
		}
	}
	return m
}

func (m *tokenMatcher) advance(token int) bool {
	m.recent = append(m.recent, token)
	longest := 0
	for _, s := range m.seqs {
		longest = max(longest, len(s))
		if len(m.recent) >= len(s) && slices.Equal(m.recent[len(m.recent)-len(s):], s) {
			m.recent = m.recent[:0]
			return true
		}
	}
	if len(m.recent) > longest {
		m.recent = slices.Delete(m.recent, 0, len(m.recent)-longest)
	}
	return false
}

func (m *tokenMatcher) reset() { m.recent = m.recent[:0] }

// budgetSampler limits the tokens of a thinking block as llama-server's
// --reasoning-budget does: after budget tokens it finishes the current
// character, then forces the message and end tag. A later start tag
// starts a new budget. inner draws every other token; nil is greedy.
//
// The scheduler calls a request's sampler once per generated token, in
// order, so the sampler learns each accepted token from the history the
// next call passes.
type budgetSampler struct {
	inner      nlp.TokenSampler
	start, end tokenMatcher
	forced     []int
	budget     int
	complete   func(token int) bool // the token's text ends a whole character
	state      budgetState
	remaining  int
	forcePos   int
	seen       int // history length at the last call; -1 before the first, whose history is the prompt
}

func newBudgetSampler(inner nlp.TokenSampler, start, end, forced []int, budget int, complete func(int) bool, prompt []int) *budgetSampler {
	s := &budgetSampler{inner: inner, start: newTokenMatcher(start), end: newTokenMatcher(end),
		forced: forced, budget: budget, complete: complete, seen: -1}
	for _, token := range prompt {
		s.accept(token, true)
	}
	return s
}

func (s *budgetSampler) Sample(logits []float64) int { return s.SampleWithHistory(logits, nil) }

func (s *budgetSampler) SampleWithHistory(logits []float64, history []int) int {
	if s.seen >= 0 && s.seen <= len(history) {
		for _, token := range history[s.seen:] {
			s.accept(token, false)
		}
	}
	s.seen = len(history) // the next call's history adds this draw
	if s.state == budgetForcing && s.forcePos < len(s.forced) {
		return s.forced[s.forcePos]
	}
	if s.inner == nil {
		return sampling.Argmax(logits)
	}
	return s.inner.SampleWithHistory(logits, history)
}

func (s *budgetSampler) arm() {
	s.state, s.remaining, s.forcePos = budgetCounting, s.budget, 0
	s.end.reset()
	if s.remaining <= 0 {
		s.state = budgetForcing
	}
}

// accept advances the state machine by one token. Prompt tokens have no
// generated text to finish, so they count as whole characters, and they
// are never taken for forced ones.
func (s *budgetSampler) accept(token int, prompt bool) {
	switch s.state {
	case budgetIdle, budgetDone:
		if s.start.advance(token) {
			s.arm()
		}
	case budgetCounting, budgetWaitUTF8:
		if s.end.advance(token) {
			s.state = budgetDone
			return
		}
		whole := prompt || s.complete == nil || s.complete(token)
		switch {
		case s.state == budgetWaitUTF8:
			if whole {
				s.state, s.forcePos = budgetForcing, 0
				s.end.reset()
			}
		default:
			s.remaining--
			if s.remaining <= 0 {
				if whole {
					s.state, s.forcePos = budgetForcing, 0
				} else {
					s.state = budgetWaitUTF8
				}
				s.end.reset()
			}
		}
	case budgetForcing:
		ended := s.end.advance(token)
		// llama.cpp also counts a prompt token after the start tag as forced,
		// so a zero budget after a prompt's "<think>\n" forces nothing.
		if !prompt {
			s.forcePos++
		}
		if ended || s.forcePos >= len(s.forced) {
			s.state = budgetDone
		}
	}
}

// utf8Complete reports whether text ends with a whole UTF-8 character, as
// llama.cpp's common_utf8_is_complete.
func utf8Complete(text string) bool {
	if text == "" {
		return true
	}
	for i := 1; i <= min(4, len(text)); i++ {
		c := text[len(text)-i]
		if c&0xC0 != 0x80 {
			expected := 1
			switch {
			case c >= 0xF0:
				expected = 4
			case c >= 0xE0:
				expected = 3
			case c >= 0xC0:
				expected = 2
			}
			return i >= expected
		}
	}
	return false
}

// reasoningBudget wraps sampler with the request's thinking budget. Like
// llama-server it applies to chat replies whose template marks thinking,
// and it reads the prompt to start inside a thinking block it opened.
func (s *server) reasoningBudget(req completionRequest, tags *reasoningTags, sampler nlp.TokenSampler, prompt []int) (nlp.TokenSampler, error) {
	budget := -1
	switch {
	case req.ReasoningBudgetTokens != nil:
		budget = *req.ReasoningBudgetTokens
	case req.ThinkingBudgetTokens != nil:
		budget = *req.ThinkingBudgetTokens
	}
	if budget < -1 {
		return nil, fmt.Errorf("reasoning_budget_tokens must be -1 or more")
	}
	if budget == -1 && s.cfg.Generation.ReasoningBudget != nil {
		budget = *s.cfg.Generation.ReasoningBudget
	}
	if budget < 0 || tags == nil {
		return sampler, nil
	}
	message := s.cfg.Generation.ReasoningBudgetMessage
	if req.ReasoningBudgetMessage != nil {
		message = *req.ReasoningBudgetMessage
	}
	tok := s.cfg.Tokenizer
	end := tok.EncodeSpecial(tags.close)
	forced := append(tok.EncodeSpecial(message), end...)
	complete := func(id int) bool { return utf8Complete(tok.Decode([]int{id})) }
	return newBudgetSampler(sampler, tok.EncodeSpecial(tags.open), end, forced, budget, complete, prompt), nil
}
