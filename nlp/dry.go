package nlp

import (
	"math"
	"slices"
	"sync"
)

// DRY ("Don't Repeat Yourself", p-e-w 2024 — the llama.cpp/koboldcpp repetition
// sampler, §T573/§R234) penalizes tokens that would EXTEND a sequence already seen
// earlier in the context. Where the classic repeat/frequency/presence penalties act on
// individual token counts and NoRepeatNGramBlock on one fixed n, DRY matches VARIABLE-
// length suffixes: if the last k tokens already occurred earlier and the candidate
// token is exactly what followed them back then, that candidate's logit is reduced by
//
//	multiplier · base^(k − allowedLength)   for k ≥ allowedLength,
//
// so longer would-be repetitions are punished exponentially harder — this catches the
// sequence-level loops (whole phrases, list items, code lines) that per-token
// penalties structurally miss, while leaving short natural collocations (k below
// allowedLength) untouched.
//
// Sequence breakers are token ids across which matches may not extend (text-level
// implementations break on "\n", ":", quotes; pass the corresponding ids for the
// vocabulary in use) — they stop, say, a Markdown bullet prefix from counting as a
// "repetition" of the previous bullet.
//
// In plain terms: the model gets discouraged from continuing a sentence the exact way
// it already did before, and the more of it it is about to repeat, the stronger the
// discouragement.

// Each draw owns its Z-array scratch until it returns, including when several
// requests sample concurrently.
var dryMatchPool = sync.Pool{New: func() any { return new([]int) }}

// applyDRY subtracts repetition penalties in place. Reversing the window
// conceptually turns every suffix comparison into a prefix comparison. The
// Z algorithm finds all of these prefix lengths in one linear scan.
func (s *Sampler) applyDRY(logits []float64, history []int) {
	if s.DRYMultiplier <= 0 || len(history) == 0 {
		return
	}
	window := history
	if s.DRYRange > 0 && len(window) > s.DRYRange {
		window = window[len(window)-s.DRYRange:]
	}
	allowed := s.DRYAllowedLen
	if allowed <= 0 {
		allowed = 2
	}
	base := s.DRYBase
	if base <= 0 {
		base = 1.75
	}

	breaker := map[int]bool{}
	for _, id := range s.DRYBreakers {
		breaker[id] = true
	}
	n := len(window)
	// Matching tokens have identical breaker membership on both sides.
	// The first breaker in the reversed prefix therefore bounds all matches.
	limit := n - 1
	if len(breaker) > 0 {
		for i := n - 1; i >= 0; i-- {
			if breaker[window[i]] {
				limit = min(limit, n-1-i)
				break
			}
		}
	}
	if limit < allowed {
		return
	}

	scratch := dryMatchPool.Get().(*[]int)
	defer dryMatchPool.Put(scratch)
	*scratch = slices.Grow((*scratch)[:0], limit)[:limit]
	z := *scratch
	// Only the strongest match for each candidate affects its logit.
	// Keep its length so a long loop needs just one power per token ID.
	best := map[int]int{}
	increasing := base > 1
	left, right := 0, 0
	for j := 1; j <= n-allowed; j++ {
		// [left, right) is the rightmost match of the reversed prefix.
		// Inside it, the match at j is already known up to right.
		k := 0
		if j < right {
			k = min(z[j-left], right-j)
		}
		for k < limit && k < n-j && window[n-1-k] == window[n-1-j-k] {
			k++
		}
		if j+k > right {
			left, right = j, j+k
		}
		// Reuse only ever indexes j-left < right-left <= limit.
		if j < len(z) {
			z[j] = k
		}
		if k < allowed {
			continue
		}
		id := window[n-j]
		if uint(id) >= uint(len(logits)) || breaker[id] {
			continue
		}
		prev := best[id]
		if prev == 0 || increasing && k > prev || !increasing && k < prev {
			best[id] = k
		}
	}
	for id, k := range best {
		// Round the penalty before subtraction, including on FMA targets.
		p := float64(s.DRYMultiplier * math.Pow(base, float64(k-allowed)))
		if p > 0 {
			logits[id] -= p
		}
	}
}
