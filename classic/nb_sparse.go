package classic

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// Cache the log likelihood at zero and the magnitude of the terms
// before cancellation. Rebuild on every successful fit.
type nbZero struct{ score, magnitude float64 }

func (m *GaussianNB) prepareZeros() {
	m.zero = nil
	if m.nFeat < 96 || m.nFeat > 1<<20 {
		return
	}
	z := make([]nbZero, len(m.classes))
	for c, prior := range m.logPrior {
		score, mag := prior, math.Abs(prior)
		for j, mu := range m.theta[c] {
			inv, logN := m.invSigma[c][j], m.logNorm[c][j]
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
}

// Replace only the quadratic losses of stored features. The dense
// and sparse sums have different rounding, so accept only when the
// largest two scores remain separated under either evaluation order.
func nbSparseWinner[I int | uint16](m *GaussianNB, cols []I, values []float64, proba bool) int {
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
			return -1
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
		return winner
	}
	return -1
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
					m.jointInto(x[i], dst)
					nbNormalize(dst)
				} else {
					clear(dst)
					dst[c] = 1
				}
			}
		}
	}
	if len(x)*(d+16*k) >= 1<<17 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(len(x), work)
	} else {
		work(0, len(x))
	}
	return true
}
