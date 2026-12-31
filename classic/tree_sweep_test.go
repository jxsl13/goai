package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Evaluate every legal cut with a fresh class-count reduction. Do not
// use the running entropy estimate, tie codes or the best-cost filter.
func exhaustiveCART(b *cartBuilder, order []int, f, minLeaf int, total []int, limit float64) (float64, int, bool) {
	n := len(order)
	left := make([]int, len(total))
	best, cut, ok := limit, 0, false
	var sum, sq, ls, lq float64
	if b.regression {
		for _, i := range order {
			v := b.yf[i]
			sum += v
			sq += v * v
		}
	}
	for p := 1; p < n; p++ {
		i := order[p-1]
		if b.regression {
			v := b.yf[i]
			ls += v
			lq += v * v
		} else {
			left[b.yi[i]]++
		}
		if p < minLeaf || n-p < minLeaf || b.x[order[p]][f]-b.x[i][f] <= featureThreshold {
			continue
		}
		var cost float64
		if b.regression {
			costL := lq - ls*ls/float64(p)
			costR := (sq - lq) - (sum-ls)*(sum-ls)/float64(n-p)
			cost = costL + costR
		} else if b.cfg.criterion == Gini {
			// Sum counts from scratch, then use the original single
			// expression to preserve ARM64 multiply-add contraction.
			var l, r float64
			for j, c := range left {
				l += float64(c) * float64(c)
				r += float64(total[j]-c) * float64(total[j]-c)
			}
			a, b := float64(p), float64(n-p)
			cost = a*(1-l/(a*a)) + b*(1-r/(b*b))
		} else {
			cost = b.weightedImpurityClf(left, p) + b.weightedImpurityClfComp(left, total, n-p)
		}
		if cost < best {
			best, cut, ok = cost, p, true
		}
	}
	return best, cut, ok
}

func TestCARTSweepMatchesExhaustive(t *testing.T) {
	rng := rand.New(rand.NewPCG(724, 407))
	for _, n := range []int{8, 31, 32, 129, 513, 8192} {
		for _, k := range []int{2, 5, 39} {
			x, y, z := synthFitData(n, 6, k)
			for i, row := range x {
				row[1] = math.Round(5 * row[1])
				row[2] = float64(i%3) * featureThreshold * .75
				row[3] = 0
				row[4] = row[0]
				if i%7 == 0 {
					y[i] = 0
				}
			}
			for _, criterion := range []Criterion{Gini, Entropy, MSE} {
				b := cartBuilder{x: x, yi: y, yf: z, nClasses: k, regression: criterion == MSE, cfg: cartConfig{criterion: criterion}}
				b.initColumns(n, 6)
				if b.codes[2] != nil || b.codes[3] == nil {
					t.Fatalf("invalid codes for n=%d", n)
				}
				for _, stride := range []int{1, 2, 7} {
					keep := make([]bool, n)
					total := make([]int, k)
					for i := range keep {
						if rng.IntN(stride) == 0 {
							keep[i] = true
							total[y[i]]++
						}
					}
					for _, minLeaf := range []int{1, 3, n/5 + 1} {
						limit := math.Inf(1)
						for f, col := range b.cols {
							order := slices.DeleteFunc(slices.Clone(col), func(i int) bool { return !keep[i] })
							want, cut, ok := exhaustiveCART(&b, order, f, minLeaf, total, limit)
							got, p, found := b.sweepInto(order, f, minLeaf, total, b.leftCnt, limit)
							if found != ok || p != cut || math.Float64bits(got) != math.Float64bits(want) {
								t.Fatalf("criterion=%v n=%d k=%d f=%d stride=%d leaf=%d got %v/%d/%g want %v/%d/%g", criterion, n, k, f, stride, minLeaf, found, p, got, ok, cut, want)
							}
							limit = want
						}
					}
				}
			}
		}
	}
}

func TestCARTNearTieCanSeparate(t *testing.T) {
	b := cartBuilder{x: [][]float64{{0}, {.75 * featureThreshold}, {1.5 * featureThreshold}, {1}, {1}, {1}, {1}, {1}}, yi: []int{0, 1, 1, 1, 1, 1, 1, 1}, nClasses: 2, cfg: defaultTreeConfig(false)}
	b.initColumns(8, 1)
	if b.codes[0] != nil {
		t.Fatal("merged distinct values within tolerance")
	}
	if _, _, ok := b.sweepInto([]int{0, 1, 2}, 0, 1, []int{1, 2}, b.leftCnt, math.Inf(1)); ok {
		t.Fatal("near ties split")
	}
	if cost, p, ok := b.sweepInto([]int{0, 2}, 0, 1, []int{1, 1}, b.leftCnt, math.Inf(1)); !ok || cost != 0 || p != 1 {
		t.Fatal("missed split after removing middle row")
	}
}
