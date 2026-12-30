package classic

import "github.com/jxsl13/goai/internal/parallel"

// lloydAssign writes only its label interval. Each center is visited in
// ascending order and strict comparison preserves the first minimum.
func lloydAssignScalar(labels []int, scores, norms []float64) bool {
	changed := false
	k := len(norms)
	for i, old := range labels {
		row := scores[i*k : (i+1)*k]
		best, bd := 0, norms[0]-2*row[0]
		for c := 1; c < k; c++ {
			if v := norms[c] - 2*row[c]; v < bd {
				best, bd = c, v
			}
		}
		if best != old {
			labels[i] = best
			changed = true
		}
	}
	return changed
}

func lloydParallel(labels []int, scores, norms []float64, changes []bool) bool {
	k := len(norms)
	n := len(labels)
	parallel.Rows(len(changes), func(lo, hi int) {
		for b := lo; b < hi; b++ {
			start, stop := n*b/len(changes), n*(b+1)/len(changes)
			changes[b] = lloydAssign(labels[start:stop], scores[start*k:stop*k], norms)
		}
	})
	for _, changed := range changes {
		if changed {
			return true
		}
	}
	return false
}

// Accumulate in input order to preserve each centroid's exact sum.
func lloydAccumulateScalar(x []float64, labels, counts []int, sums []float64, d int) {
	for i, c := range labels {
		counts[c]++
		sc := sums[c*d : (c+1)*d]
		row := x[i*d : (i+1)*d]
		for j, v := range row {
			sc[j] += v
		}
	}
}
