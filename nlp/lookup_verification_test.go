package nlp

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/sampling"
)

func TestLookupVerificationMatchesOneHotDraft(t *testing.T) {
	guesses := []int{2, 1, 0}
	for _, p := range [][]float64{{0.25, 0.5, 0.25}, {0, 1, 0}, {1, 0, 0}, {0, 0, 1}, {0, 0, 0}} {
		for k := 0; k <= len(guesses); k++ {
			ps := make([][]float64, k+1)
			qs := make([][]float64, k)
			for i := range ps {
				ps[i] = p
			}
			for i, g := range guesses[:k] {
				qs[i] = make([]float64, len(p))
				qs[i][g] = 1
			}
			for seed := range uint64(64) {
				control := rand.New(rand.NewPCG(seed, 29))
				candidate := rand.New(rand.NewPCG(seed, 29))
				want := SpeculativeRun(ps, qs, guesses[:k], control)
				calls := 0
				got := sampling.VerifyLookup(guesses[:k], func(i int) []float64 {
					if i != calls {
						t.Fatalf("row %d requested after %d calls", i, calls)
					}
					calls++
					return p
				}, candidate)
				if !slices.Equal(got, want) || calls != len(want) || candidate.Uint64() != control.Uint64() {
					t.Fatalf("seed %d, target %v, guesses %v: got %v in %d calls, want %v", seed, p, guesses[:k], got, calls, want)
				}
			}
		}
	}
}
