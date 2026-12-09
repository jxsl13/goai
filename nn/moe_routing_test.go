package nn_test

import (
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"

	"github.com/jxsl13/goai/nn"
)

// Preserve the full stable-sort router as a reference for rounding, underflow
// and ties at the cutoff. The biased router combines the raw sigmoid weights.
func TestSparseRouterMatchesStableSort(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	for _, n := range []int{0, 1, 7, 16, 17, 64, 256, 1025} {
		for trial := range 5 {
			x, b := make([]float64, n), make([]float64, n)
			for i := range x {
				x[i] = rng.NormFloat64() * 8
				b[i] = float64(i%5) - 2
				switch trial {
				case 1:
					x[i] = float64(i % 3)
				case 2:
					x[i] *= 1000
				case 3:
					if i%7 == 0 {
						x[i] = math.NaN()
					}
				case 4:
					if i%7 == 0 {
						x[i] = math.Inf(1)
					}
				}
			}
			for mode := range 3 {
				scores := make([]float64, n)
				if mode == 0 {
					maximum := math.Inf(-1)
					for _, v := range x {
						if v > maximum {
							maximum = v
						}
					}
					var sum float64
					for i, v := range x {
						scores[i] = math.Exp(v - maximum)
						sum += scores[i]
					}
					for i := range scores {
						scores[i] /= sum
					}
				} else {
					for i, v := range x {
						if v >= 0 {
							scores[i] = 1 / (1 + math.Exp(-v))
						} else {
							e := math.Exp(v)
							scores[i] = e / (1 + e)
						}
					}
				}
				order := make([]int, n)
				for i := range order {
					order[i] = i
				}
				sort.SliceStable(order, func(i, j int) bool {
					a, c := scores[order[i]], scores[order[j]]
					if mode == 2 {
						a += b[order[i]]
						c += b[order[j]]
					}
					return a > c
				})
				for _, k := range []int{-1, 0, 1, 2, 8, 16, 17, n, n + 1} {
					var got []int
					var weights []float64
					switch mode {
					case 0:
						got, weights = nn.TopKGating(x, k)
					case 1:
						got, weights = nn.TopKGatingBiased(x, nil, k)
					case 2:
						got, weights = nn.TopKGatingBiased(x, b, k)
					}
					want := order[:max(0, min(k, n))]
					if !slices.Equal(got, want) || len(weights) != len(want) {
						t.Fatalf("n=%d k=%d mode=%d trial=%d: indices %v want %v", n, k, mode, trial, got, want)
					}
					var sum float64
					for _, e := range want {
						sum += scores[e]
					}
					for i, e := range want {
						v := scores[e] / sum
						if sum == 0 && mode != 0 {
							v = 0
						}
						if math.Float64bits(v) != math.Float64bits(weights[i]) && !(math.IsNaN(v) && math.IsNaN(weights[i])) {
							t.Fatalf("n=%d k=%d mode=%d trial=%d: weight %d = %g want %g", n, k, mode, trial, i, weights[i], v)
						}
					}
				}
			}
		}
	}
}

func TestTopKGatingRoundedCutoff(t *testing.T) {
	// exp(-745) is a positive subnormal, but after division by 2 its
	// probability ties exp(-Inf). The earlier expert keeps the third slot.
	for _, n := range []int{47, 48, 49, 256, 257} {
		logits := make([]float64, n)
		for i := range logits {
			logits[i] = -745
		}
		logits[0], logits[1], logits[2] = 0, 0, math.Inf(-1)
		ids, weights := nn.TopKGating(logits, 3)
		if !slices.Equal(ids, []int{0, 1, 2}) || !slices.Equal(weights, []float64{0.5, 0.5, 0}) {
			t.Errorf("%d experts: got IDs %v and weights %v", n, ids, weights)
		}
	}
}

func TestTopKGatingAdjacentNormalProbabilities(t *testing.T) {
	logits := make([]float64, 128)
	for i := 7; i < len(logits); i++ {
		logits[i] = math.Inf(-1)
	}
	// Adjacent logits near this value can have distinct exponentials that
	// become equal normal probabilities when divided by the common sum.
	logits[5] = -0x1.14p-3
	logits[6] = math.Nextafter(logits[5], 0)
	a, b := math.Exp(logits[5]), math.Exp(logits[6])
	sum := 5.0 + a + b
	first, second := 5, 6
	if b/sum > a/sum {
		first, second = second, first
	}
	for _, k := range []int{6, 7} {
		ids, _ := nn.TopKGating(logits, k)
		want := []int{0, 1, 2, 3, 4, first, second}
		if !slices.Equal(ids, want[:k]) {
			t.Errorf("k=%d: IDs %v, want %v", k, ids, want[:k])
		}
	}
}

func BenchmarkTopKGating256x8(b *testing.B) {
	rng := rand.New(rand.NewPCG(123, 456))
	var logits [64][256]float64
	for i := range logits {
		for j := range logits[i] {
			logits[i][j] = rng.NormFloat64()
		}
	}
	b.ReportAllocs()
	row := 0
	for b.Loop() {
		nn.TopKGating(logits[row][:], 8)
		row = (row + 1) % len(logits)
	}
}
