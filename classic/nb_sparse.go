package classic

import (
	"math"
	"math/bits"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// Cache the log likelihood at zero and the magnitude of the terms
// before cancellation. Rebuild on every successful fit.
type nbZero struct{ score, magnitude float64 }

func (m *GaussianNB) prepareZeros(owners []int) {
	m.zero = nil
	m.exclusive = nil
	m.zeroBound = 0
	if m.nFeat < 96 || m.nFeat > 1<<20 {
		return
	}
	z := make([]nbZero, len(m.classes))
	for c, prior := range m.logPrior {
		score, mag := prior, math.Abs(prior)
		weights, logs := m.invSigma[c], m.logNorm[c]
		for j, mu := range m.theta[c] {
			inv, logN := weights[j], logs[j]
			if !(inv >= 0 && inv <= 1e140) {
				return
			}
			loss := .5 * mu * mu * inv
			score += logN - loss
			mag += math.Abs(logN) + loss
		}
		if !(mag < 1e280) {
			return
		}
		z[c] = nbZero{score, mag}
	}
	m.zero = z
	if len(z) < 4 || !(m.epsilon > 0) {
		return
	}
	// Store a one-based candidate for a feature only if every other
	// class has zero mean and variance equal to smoothing alone.
	for _, base := range z {
		m.zeroBound = max(m.zeroBound, base.magnitude)
	}
	if owners != nil {
		for j, mask := range owners {
			owners[j] = 0
			if mask != 0 && mask&(mask-1) == 0 {
				owners[j] = bits.TrailingZeros(uint(mask)) + 1
				m.exclusive = owners
			}
		}
		return
	}
	for j := range m.nFeat {
		owner := 0
		for c, row := range m.theta {
			if row[j] == 0 && m.sigma[c][j] == m.epsilon {
				continue
			}
			if owner != 0 {
				owner = 0
				break
			}
			owner = c + 1
		}
		if owner != 0 {
			if m.exclusive == nil {
				m.exclusive = make([]int, m.nFeat)
			}
			m.exclusive[j] = owner
		}
	}
}

// For an exclusive coordinate all rivals pay at least the same
// quadratic loss. Bound their remaining positive terms by zeroBound
// and the candidate's negative terms by its zero magnitude plus its
// stored-coordinate losses. The factor of two covers rounding with
// ample slack for at most 2^20 features. A gap above 750 also makes
// every losing exponential round to zero.
func nbExclusiveWinner[I int | uint16](m *GaussianNB, cols []I, values []float64) int {
	for i, index := range cols {
		c := m.exclusive[index] - 1
		if c < 0 {
			continue
		}
		x := values[i]
		loss := .5 * x * x * (1 / m.epsilon)
		if !(loss > 2*(m.zeroBound+750) && loss < 1e280) {
			continue
		}
		bound := m.zero[c].magnitude
		theta, inv := m.theta[c], m.invSigma[c]
		for p, j := range cols {
			delta := values[p] - theta[j]
			bound += .5 * delta * delta * inv[j]
		}
		if loss > 2*(m.zeroBound+bound+750) {
			return c
		}
		break
	}
	return -1
}

// Replace only the quadratic losses of stored features. The dense
// and sparse sums have different rounding, so accept only when the
// largest two scores remain separated under either evaluation order.
func nbSparseWinner[I int | uint16](m *GaussianNB, cols []I, values []float64, proba bool) int {
	winner, _ := nbSparseDecision(m, cols, values, proba, nil)
	return winner
}

// scores is optional workspace for identifying zero posterior entries.
func nbSparseDecision[I int | uint16](m *GaussianNB, cols []I, values []float64, proba bool, scores []float64) (int, bool) {
	if m.exclusive != nil {
		if c := nbExclusiveWinner(m, cols, values); c >= 0 {
			return c, false
		}
	}
	best, second := math.Inf(-1), math.Inf(-1)
	winner := -1
	var bound float64
	for c, z := range m.zero {
		theta, inv := m.theta[c], m.invSigma[c]
		score, mag := z.score, z.magnitude
		for p, index := range cols {
			j := int(index)
			mu, w := theta[j], inv[j]
			v := values[p] - mu
			old, loss := .5*mu*mu*w, .5*v*v*w
			score += old - loss
			mag += old + loss
		}
		if !(mag < 1e280) {
			return -1, false
		}
		if scores != nil {
			scores[c] = score
		}
		bound = max(bound, mag)
		if score > best {
			second, best, winner = best, score, c
		} else if score > second {
			second = score
		}
	}
	// Allow 64 binary64 epsilons per feature for both reductions,
	// the individual products and the rounded bound itself. The floor
	// covers subnormal losses even after scaling by the largest accepted
	// inverse variance. A gap above 750 also makes every losing
	// exponential round to zero under the original normalization.
	margin := 64*0x1p-52*float64(m.nFeat+2)*bound + 1e-160
	if proba {
		margin += 750
	}
	if best-second > margin {
		return winner, false
	}
	if scores != nil {
		// Even when the top two scores are close, the same error
		// allowance can certify that other classes round to zero.
		count := 0
		for i, v := range scores {
			if best-v > margin {
				scores[i] = math.Inf(-1)
				count++
			}
		}
		if count > len(scores)/2 {
			return -1, true
		}
	}
	return -1, false
}

func (m *GaussianNB) probeSparse(row []float64, proba bool) int {
	var r olsRow
	r.scan(row, 0)
	if r.count < 0 {
		return -1
	}
	var values [32]float64
	for i, j := range r.cols[:r.count] {
		values[i] = row[j]
	}
	return nbSparseWinner(m, r.cols[:r.count], values[:r.count], proba)
}

func (m *GaussianNB) sparseBatch(x [][]float64, rows []float64, labels []int, proba bool) bool {
	d, k := m.nFeat, len(m.classes)
	if m.zero == nil || d*k < 768 || d > binaryMaxFeatures || len(x) < 16 || (!proba && labels == nil) {
		return false
	}
	// Avoid scalar replays on dense batches and overlapping posteriors.
	for i := range 4 {
		if m.probeSparse(x[i*len(x)/4], proba) < 0 {
			return false
		}
	}
	work := func(lo, hi int) {
		var replay nbReplay
		for i := lo; i < hi; i++ {
			c := m.probeSparse(x[i], proba)
			if labels != nil {
				if c < 0 {
					labels[i] = m.jointArgmax(x[i])
				} else {
					labels[i] = m.classes[c]
				}
			} else {
				dst := rows[i*k:][:k]
				if c < 0 {
					if k >= 8 && k <= 512 && d <= nbWideFeatures {
						replay.add(m, x[i], dst)
						continue
					}
					m.jointInto(x[i], dst)
					nbNormalize(dst)
				} else {
					clear(dst)
					dst[c] = 1
				}
			}
		}
		replay.finish(m)
	}
	if len(x)*(d+16*k) >= 1<<17 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(len(x), work)
	} else {
		work(0, len(x))
	}
	return true
}

// Group unresolved posteriors even when separated by confident
// predictions. Only the exact ordered scoring kernel writes their
// probabilities. Keep row references local to this worker.
type nbReplay struct {
	src, dst [16][]float64
	count    int
	scores   *nbBuffer
}

func (r *nbReplay) add(m *GaussianNB, src, dst []float64) {
	r.src[r.count], r.dst[r.count] = src, dst
	r.count++
	if r.count == len(r.src) {
		r.flush(m)
	}
}

func (r *nbReplay) flush(m *GaussianNB) {
	k := len(m.classes)
	if r.scores == nil {
		r.scores = nbScratch(k)
	}
	out := r.scores.packed[:r.count*k]
	m.scoreRange(r.src[:r.count], out, nil, true, 16, 0, 1, nil)
	for i, dst := range r.dst[:r.count] {
		copy(dst, out[i*k:][:k])
	}
	r.count = 0
}

func (r *nbReplay) finish(m *GaussianNB) {
	if r.count >= 4 {
		r.flush(m)
	}
	for i, dst := range r.dst[:r.count] {
		m.jointInto(r.src[i], dst)
		nbNormalize(dst)
	}
	if r.scores != nil {
		r.scores.release()
	}
}
