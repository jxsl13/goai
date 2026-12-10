package gpu

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestVerifyWindowMatchesDistributions(t *testing.T) {
	// Ties select the earliest index. A leading NaN keeps index zero in greedy mode.
	logits := []float32{0, 3, 3, 5, 0, 1, 0, 1, 5}
	for _, temp := range []float64{0, -1, 0.8} {
		sampler := &nlp.Sampler{Temperature: temp}
		rows := slices.Clone(logits)
		if temp <= 0 {
			rows[3] = float32(math.NaN())
		}
		for _, guesses := range [][]int{nil, {1, 0}, {1, 2}, {2, 0}} {
			var ps, qs [][]float64
			for i := 0; i <= len(guesses); i++ {
				row := rows[i*3 : i*3+3]
				ps = append(ps, sampler.Dist([]float64{float64(row[0]), float64(row[1]), float64(row[2])}))
				if i < len(guesses) {
					q := make([]float64, 3)
					q[guesses[i]] = 1
					qs = append(qs, q)
				}
			}
			for seed := range uint64(12) {
				want := nlp.SpeculativeRun(ps, qs, guesses, rand.New(rand.NewPCG(seed, 7)))
				got := verifyWindow(sampler, rows, 3, qs, guesses, rand.New(rand.NewPCG(seed, 7)))
				if !slices.Equal(got, want) {
					t.Fatalf("temperature %g, guesses %v, seed %d: got %v, want %v", temp, guesses, seed, got, want)
				}
			}
		}
	}
}
