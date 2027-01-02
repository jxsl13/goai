package classic

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// Bound each worker's score scratch to 4 × 96 doubles.
const lloydLimit = 96

type lloydRanks struct {
	best          [4]int
	first, second [4]float64
}

// Even a single step can avoid the full score matrix. Retain the
// backend product for very wide inputs and narrow portable cases.
func useLloydBounds(n, d, k, steps int) bool {
	if steps <= 0 || k > lloydLimit || d == 0 || d > 128 {
		return false
	}
	// With very few centers the portable scalar comparison costs
	// more than the back end's narrow matrix product.
	if !lloydPacked && k < 5 {
		return false
	}
	if lloydPacked || d <= 2 {
		return true
	}
	if runtime.GOMAXPROCS(0) == 1 || parallel.Workers() == 1 {
		return d <= 64
	}
	return n*k*d >= 1<<16
}

// A point's nearest and second nearest distances can close by at most
// the sum of the winning center's movement and the largest movement.
// Retain the remaining gap across iterations and recompute every score
// whenever the gap cannot certify the old assignment.
func lloydBounded(x, centers [][]float64, labels []int, d, maxIter int) {
	lloydRun(x, centers, labels, d, maxIter, nil)
}

// Indexed rows use the same pruning and tie handling as dense rows.
func lloydRun(x, centers [][]float64, labels []int, d, maxIter int, p *indexedLloyd) {
	n, k := len(labels), len(centers)
	norms := make([]float64, n)
	var largest float64
	for i, row := range x {
		var norm float64
		for _, v := range row {
			norm += v * v
		}
		norms[i] = norm
		largest = max(largest, norm)
	}
	work := n * k * d
	if p != nil && p.csr != nil {
		work = 4 * n * k
		for i := range n {
			id := i
			if p.reps != nil {
				id = p.reps[i]
			}
			vals := p.csr.row(id).vals
			work += len(vals) * k
			if p.unit {
				norms[i] = float64(len(vals))
				largest = max(largest, norms[i])
				continue
			}
			var norm float64
			for _, v := range vals {
				norm += v * v
			}
			norms[i] = norm
			largest = max(largest, norm)
		}
	} else if p != nil {
		work = 0
		for i, row := range p.rows {
			norms[i] = float64(len(row))
			largest = max(largest, norms[i])
			work += k * (len(row) + 4)
		}
	}
	gaps := make([]float64, n)
	movement := make([]float64, k)
	cnorm := make([]float64, k)
	counts := make([]int, k)
	sums := make([]float64, k*d)
	var packed []float64
	if lloydPacked || p != nil {
		packed = make([]float64, ((k+7)&^7)*d)
	}
	workers := min(parallel.Workers(), runtime.GOMAXPROCS(0), max(1, work/(1<<16)))
	changes := make([]bool, workers)
	if p != nil && k > lloydLimit {
		p.extra = make([]float64, workers*4*((k+7)&^7))
	}
	var grouped func()
	if p == nil && workers >= 4 && k >= 4 && n*d >= 1<<18 && d%8 == 0 {
		grouped = lloydGroupedUpdate(x, labels, counts, sums, d)
	}
	var maxMove, slack float64
	assign := func(lo, hi int) {
		var scores [4 * lloydLimit]float64
		var ids [4]int
		width := (k + 7) &^ 7
		for b := lo; b < hi; b++ {
			changed := false
			used := 0
			for i := n * b / workers; i < n*(b+1)/workers; i++ {
				old := labels[i]
				if gaps[i] > 0 {
					gaps[i] -= movement[old] + maxMove + slack
					if gaps[i] > 0 {
						continue
					}
				}
				ids[used] = i
				used++
				if used == 4 {
					lloydScoreFour(scores[:], x, ids, packed, centers, width)
					// Vector min/max require finite scores. The slack guard
					// excludes nonfinite norms and possible dot overflows.
					if k >= 2 && slack < math.Inf(1) {
						var out lloydRanks
						lloydRankFour(&out, scores[:], cnorm, width)
						for r, id := range ids {
							if out.best[r] != labels[id] {
								changed = true
							}
							labels[id] = out.best[r]
							gaps[id] = math.Sqrt(max(0, norms[id]+out.second[r])) - math.Sqrt(max(0, norms[id]+out.first[r])) - slack
						}
					} else {
						for r, id := range ids {
							if lloydChoose(scores[r*width:][:k], cnorm, norms, gaps, labels, id, slack) {
								changed = true
							}
						}
					}
					used = 0
				}
			}
			for _, i := range ids[:used] {
				lloydScores(scores[:width], x[i], centers)
				if lloydChoose(scores[:k], cnorm, norms, gaps, labels, i, slack) {
					changed = true
				}
			}
			changes[b] = changed
		}
	}
	if p != nil {
		assign = func(lo, hi int) {
			p.assign(lo, hi, changes, packed, cnorm, norms, gaps, movement, labels, maxMove, slack)
		}
	}
	for iter := range maxIter {
		for c, row := range centers {
			if p != nil && iter > 0 && !p.changed[c] {
				continue
			}
			var norm float64
			for j, v := range row {
				norm += v * v
				if p != nil {
					packed[j*((k+7)&^7)+c] = v
				} else if lloydPacked {
					packed[(c/8*d+j)*8+c%8] = v
				}
			}
			cnorm[c] = norm
			largest = max(largest, norm)
		}
		// Each length-d dot has error bounded by gamma_d times the
		// sum of absolute products, at most the largest squared norm
		// by Cauchy-Schwarz. Allow 256 machine epsilons per term for
		// both norms, the dot, subtraction and movement rounding.
		// |sqrt(a)-sqrt(b)| <= sqrt(|a-b|) covers cancellation near zero.
		// Charge this allowance both when storing and when using a gap.
		// Keep a floor for subnormals and disable pruning near overflow.
		slack = math.Inf(1)
		if largest < 1e290 && d <= 1<<20 {
			slack = math.Sqrt(max(1e-280, largest) * float64(d+4) * 0x1p-44)
		}
		if workers == 1 {
			assign(0, 1)
		} else {
			parallel.Rows(workers, assign)
		}
		changed := false
		for _, flag := range changes {
			changed = changed || flag
		}
		if !changed && iter > 0 {
			return
		}
		if p != nil {
			p.update(labels, counts, sums, d)
		} else {
			clear(counts)
			clear(sums)
			if grouped != nil {
				grouped()
			} else {
				lloydAccumulateRows(x, labels, counts, sums, d)
			}
		}
		moved := false
		maxMove = 0
		for c, row := range centers {
			movement[c] = 0
			if counts[c] == 0 || p != nil && !p.changed[c] {
				continue
			}
			var dist float64
			for j, old := range row {
				v := sums[c*d+j] / float64(counts[c])
				moved = moved || v != old
				delta := v - old
				dist += delta * delta
				row[j] = v
			}
			movement[c] = math.Sqrt(dist)
			maxMove = max(maxMove, movement[c])
		}
		if !moved {
			return
		}
	}
}

func lloydScores(scores, row []float64, centers [][]float64) {
	c := 0
	for ; c+4 <= len(centers); c += 4 {
		a, b, u, v := centers[c], centers[c+1], centers[c+2], centers[c+3]
		var s0, s1, s2, s3 float64
		for j, x := range row {
			s0 += x * a[j]
			s1 += x * b[j]
			s2 += x * u[j]
			s3 += x * v[j]
		}
		scores[c], scores[c+1], scores[c+2], scores[c+3] = s0, s1, s2, s3
	}
	for ; c < len(centers); c++ {
		var sum float64
		for j, x := range row {
			sum += x * centers[c][j]
		}
		scores[c] = sum
	}
}

func lloydChoose(scores, cnorm, norms, gaps []float64, labels []int, i int, slack float64) bool {
	best := 0
	first, second := cnorm[0]-2*scores[0], math.Inf(1)
	for c := 1; c < len(scores); c++ {
		v := cnorm[c] - 2*scores[c]
		if v < first {
			first, second, best = v, first, c
		} else if v < second {
			second = v
		}
	}
	changed := best != labels[i]
	labels[i] = best
	gaps[i] = math.Sqrt(max(0, norms[i]+second)) - math.Sqrt(max(0, norms[i]+first)) - slack
	return changed
}

// Large centroid sums can dominate a parallel fit. Stable counting
// sort partitions the observation indices by label, so independent
// workers can sum whole clusters without changing addition order.
// The caller clears counts and sums before each update.
func lloydGroupedUpdate(x [][]float64, labels, counts []int, sums []float64, d int) func() {
	order := make([]int, len(labels))
	offsets := make([]int, len(counts))
	update := func(lo, hi int) {
		for c := lo; c < hi; c++ {
			if count := counts[c]; count > 0 {
				lloydSumCluster(sums[c*d:][:d], x, order[offsets[c]:][:count])
			}
		}
	}
	return func() {
		for _, c := range labels {
			counts[c]++
		}
		end := 0
		for c, count := range counts {
			end += count
			offsets[c] = end
		}
		for i := len(labels) - 1; i >= 0; i-- {
			c := labels[i]
			offsets[c]--
			order[offsets[c]] = i
		}

		parallel.Rows(len(counts), update)
	}
}
