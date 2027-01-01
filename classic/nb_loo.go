package classic

import "math"

// Removing one observation changes only its own class statistics.
// For the other classes the variance smoothing is the sole change.
type nbFoldBound struct {
	inv                []float64
	base, scale, round float64
}

func (s *nbSums) prepareBounds(d int) *nbBuffer {
	if len(s.x) < 128 || d < 4 || d > 4096 || len(s.classes) < 2 {
		return nil
	}
	s.prepareWidest()
	// Limit the reciprocal cache to 8 MiB. Large smoothing terms
	// usually make the intervals overlap, so score those folds directly.
	if !(s.smoothing >= 0 && s.smoothing <= 1e-5) || len(s.classes) > (1<<20)/d {
		return nil
	}
	// Reuse existing scratch sizes. Every eligible class overwrites
	// its whole slice before the class becomes visible to readers.
	var p *nbBuffer
	var data []float64
	size := d * len(s.classes)
	if size >= 128 && size <= 16*nbWideFeatures {
		p = nbScratch((size + 15) / 16)
		data = p.packed[:size]
	} else {
		data = make([]float64, size)
	}
	s.bounds = make([]nbFoldBound, len(s.classes))
	for c := range s.bounds {
		inv := data[c*d:][:d:d]
		var logs, scale float64
		factor := 1 / s.count[c]
		for j, v := range s.dev[c] {
			variance := v * factor
			if !(variance >= 1e-50 && variance <= 1e50) {
				scale = 0
				break
			}
			inv[j] = 1 / variance
			scale = max(scale, inv[j])
			logs += math.Log(variance)
		}
		if scale > 0 {
			s.bounds[c] = nbFoldBound{inv, s.logCount[c] - .5*logs, scale, float64(d) * 0x1p-32}
		}
	}
	return p
}

// For variance v and smoothing e, log(1+e/v) <= e/v and the
// relative decrease of the squared distance term is at most e/v.
// Thus e/min(v) times (d+distance) covers both score changes, with
// a factor of two to spare. The additional 2^-32*d*(1+distance)
// allows for rounding in the two reduction orders, reciprocals,
// log products and normalization. With d <= 4096 and |log(v)| < 116,
// even d²*116*2^-52 is below this allowance for the log sum.
func (b nbFoldBound) estimate(x, mean []float64, epsilon float64) (float64, float64) {
	distance := nbFoldDistance(x, mean, b.inv)
	score := b.base - .5*distance
	margin := b.round*(1+distance) + epsilon*b.scale*(float64(len(x))+distance)
	return score, margin
}

// Accept the largest upper endpoint only if its lower endpoint
// beats every competing upper endpoint. Otherwise repeat the cached
// classes in the original order, including ties and missing classes.
func (s *nbSums) foldLabel(i int, scores, spread []float64) (int, bool) {
	all := len(s.classes)
	widest := s.widestWithout(i)
	if widest == 0 {
		return 0, false
	}
	epsilon := s.smoothing * (widest / (s.count[all] - 1))
	best := 0
	high, runner, low := math.Inf(-1), math.Inf(-1), math.Inf(-1)
	for c := range scores {
		var score, margin float64
		if s.cached(i, c, epsilon) {
			score, margin = s.bounds[c].estimate(s.x[i], s.mean[c], epsilon)
			if !(margin >= 0 && margin < math.Inf(1)) {
				score, margin = s.foldScore(i, c, epsilon, spread), 0
			}
		} else {
			score = s.foldScore(i, c, epsilon, spread)
		}
		scores[c] = score
		upper := score + margin
		if upper > high {
			runner = high
			best, high, low = c, upper, score-margin
		} else if upper > runner {
			runner = upper
		}
	}
	if !(low > runner) {
		best, high = 0, math.Inf(-1)
		for c, v := range scores {
			if s.cached(i, c, epsilon) {
				v = s.foldScore(i, c, epsilon, spread)
			}
			if v > high {
				best, high = c, v
			}
		}
	}
	return best, true
}

func (s *nbSums) cached(i, c int, epsilon float64) bool {
	return s.bounds != nil && c != s.label[i] && s.bounds[c].inv != nil && epsilon*s.bounds[c].scale <= 1e-3
}

// A downdate subtracts a nonnegative term. Only the cancellation
// fallback can exceed the old spread, through rounding in a fresh
// mean and sum. Restrict the shortcut to well-scaled observations.
func (s *nbSums) prepareWidest() {
	all := len(s.classes)
	n := s.count[all]
	if n > 1<<20 {
		return
	}
	var largest, second, mu float64
	for j, v := range s.dev[all] {
		if v > largest {
			largest, second = v, largest
			s.widestIndex = j
		} else {
			second = max(second, v)
		}
		mu = max(mu, math.Abs(s.mean[all][j]))
	}
	if largest >= 1e-80 && largest <= 1e80 && mu*mu*n <= 1e6*largest {
		// Every input magnitude is bounded by mu + 2 sqrt(largest).
		// Recomputing a mean incurs at most 2*n*eps times that bound.
		// The true mean minimizes the squared deviations, so the extra
		// spread is at most n times this error squared plus summation
		// rounding. Under the gates above this is below 1e-6 * largest.
		s.otherBound = second + nbRecompute*largest
	}
}

func (s *nbSums) widestWithout(i int) float64 {
	all := len(s.classes)
	if s.otherBound > 0 {
		j := s.widestIndex
		v, n := s.dev[all][j], s.count[all]
		delta := s.x[i][j] - s.mean[all][j]
		rest := v - delta*delta*n/(n-1)
		if rest > s.otherBound {
			return rest
		}
	}
	return s.without(all, i, nil)
}
