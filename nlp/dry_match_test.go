package nlp

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// drySuffixOracle compares each suffix directly. This checks the penalty
// assigned to every vocabulary ID independently of the Z-array implementation.
func drySuffixOracle(s *Sampler, logits []float64, history []int) {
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
	for _, b := range s.DRYBreakers {
		breaker[b] = true
	}
	L := len(window)
	brk := make([]bool, L)
	for j, t := range window {
		brk[j] = breaker[t]
	}
	pen := map[int]float64{}
	for i := 0; i < L; i++ {
		tok := window[i]
		if tok < 0 || tok >= len(logits) || brk[i] {
			continue
		}
		k := 0
		for k < i && k < L-1 && window[i-1-k] == window[L-1-k] && !brk[i-1-k] {
			k++
		}
		if k < allowed {
			continue
		}
		p := s.DRYMultiplier * math.Pow(base, float64(k-allowed))
		if p > pen[tok] {
			pen[tok] = p
		}
	}
	for tok, p := range pen {
		logits[tok] -= p
	}
}

func TestDRYMatchesDirectSuffixPenalties(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 5678))
	for trial := range 600 {
		n := rng.IntN(280)
		period := 1 + rng.IntN(20)
		pattern := make([]int, period)
		for j := range pattern {
			pattern[j] = rng.IntN(24) - 4 // include invalid candidates in matching suffixes
		}
		history := make([]int, n)
		for j := range history {
			history[j] = pattern[j%period]
			if trial%2 == 0 && rng.IntN(9) == 0 {
				history[j] = rng.IntN(19)
			}
		}
		config := Sampler{
			DRYMultiplier: 0.8, DRYAllowedLen: rng.IntN(12),
			DRYBase: []float64{0, 0.5, 1, 1.75, math.Inf(1), math.NaN()}[trial%6],
		}
		if trial%3 != 0 {
			config.DRYBreakers = []int{pattern[0], -2}
		}
		if trial%5 != 0 {
			config.DRYRange = rng.IntN(n + 1)
		}
		before := make([]float64, 16)
		for id := range before {
			before[id] = float64(id) / 3
		}
		got, want := slices.Clone(before), slices.Clone(before)
		config.applyDRY(got, history)
		drySuffixOracle(&config, want, history)
		for id := range got {
			if math.Float64bits(got[id]) != math.Float64bits(want[id]) {
				t.Fatalf("trial %d ID %d: got %g, want %g (range %d, period %d, breakers %v)", trial, id, got[id], want[id], config.DRYRange, period, config.DRYBreakers)
			}
		}
	}
}

func TestDRYRangeAndThresholdExtremes(t *testing.T) {
	history := []int{1, 1, 1, 1, 1, 1, 1}
	for _, window := range []int{math.MinInt, -1, 0, 1, 2, len(history), math.MaxInt} {
		for _, allowed := range []int{math.MinInt, 1, len(history) - 1, len(history), math.MaxInt} {
			config := Sampler{DRYMultiplier: 1, DRYRange: window, DRYAllowedLen: allowed}
			got, want := []float64{1, 2}, []float64{1, 2}
			config.applyDRY(got, history)
			drySuffixOracle(&config, want, history)
			if !slices.Equal(got, want) {
				t.Fatalf("window %d, allowed %d: got %v, want %v", window, allowed, got, want)
			}
		}
	}
}

func TestDRYStrongestMatchPerToken(t *testing.T) {
	// Candidate 3 follows both a two-token and a longer repeated suffix.
	// Bases below one reverse the ranking, and a NaN base still has x^0 = 1.
	for _, history := range [][]int{
		{1, 2, 3, 4, 1, 2, 3, 4, 1, 2},
		{4, 1, 2, 3, 1, 2, 3, 4, 1, 2},
		{2, 2, 2, 2, 2, 2, 2, 2},
	} {
		for _, base := range []float64{0.25, 1, 1.75, math.MaxFloat64, math.Inf(1), math.NaN()} {
			s := Sampler{DRYMultiplier: 0.8, DRYAllowedLen: 2, DRYBase: base}
			got := []float64{0, 1, 2, 3, 4}
			want := slices.Clone(got)
			s.applyDRY(got, history)
			drySuffixOracle(&s, want, history)
			if !slices.Equal(got, want) {
				t.Fatalf("base %v, history %v: got %v, want %v", base, history, got, want)
			}
		}
	}
}
