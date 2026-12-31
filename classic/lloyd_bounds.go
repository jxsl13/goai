package classic

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// Bound each worker's score scratch to 4 × 96 doubles.
const lloydLimit = 96

// A full matrix product wins when there are few chances to reuse
// assignments. Large serial products also favor the packed backend.
func useLloydBounds(n, d, k, steps int) bool {
	if steps <= 8 || k > lloydLimit || d == 0 || d > 128 {
		return false
	}
	// With very few centers the portable scalar comparison costs
	// more than the back end's narrow matrix product.
	if !lloydPacked && k < 5 {
		return false
	}
	if d <= 2 {
		return true
	}
	if runtime.GOMAXPROCS(0) == 1 || parallel.Workers() == 1 {
		return !lloydPacked && d <= 4
	}
	if !lloydPacked && d > 4 && (d > 48 || k > 24) {
		return false
	}
	return n*k*d >= 1<<16
}

// A point's nearest and second nearest distances can close by at most
// the sum of the winning center's movement and the largest movement.
// Retain the remaining gap across iterations and recompute every score
// whenever the gap cannot certify the old assignment.
func lloydBounded(x, centers [][]float64, labels []int, d, maxIter int) {
	n, k := len(x), len(centers)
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
	gaps := make([]float64, n)
	movement := make([]float64, k)
	cnorm := make([]float64, k)
	counts := make([]int, k)
	sums := make([]float64, k*d)
	var packed []float64
	if lloydPacked {
		packed = make([]float64, ((k+7)&^7)*d)
	}
	workers := min(parallel.Workers(), runtime.GOMAXPROCS(0), max(1, n*k*d/(1<<14)))
	changes := make([]bool, workers)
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
					for r, id := range ids {
						if lloydChoose(scores[r*width:][:k], cnorm, norms, gaps, labels, id, slack) {
							changed = true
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
	for iter := range maxIter {
		for c, row := range centers {
			var norm float64
			for j, v := range row {
				norm += v * v
				if lloydPacked {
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
		clear(counts)
		clear(sums)
		lloydAccumulateRows(x, labels, counts, sums, d)
		moved := false
		maxMove = 0
		for c, row := range centers {
			movement[c] = 0
			if counts[c] == 0 {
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
