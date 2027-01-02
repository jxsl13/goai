package classic

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sort"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR fits a diagonal Gaussian mixture to finite compressed rows.
// Missing entries are zero. Model parameters and responsibilities are
// dense, but the sample matrix stays compressed. Grouping zero terms
// changes rounding and can change the local optimum compared with Fit.
func (m *GaussianMixture) FitCSR(x CSR) error {
	n, d, k := len(x.RowPtr)-1, x.Cols, m.cfg.k
	if m.cfg.covariance != GMMDiag || n <= 0 || d <= 0 || k < 1 || k > n || !(m.cfg.regCovar >= 0) || math.IsInf(m.cfg.regCovar, 0) {
		return fmt.Errorf("classic: gmm FitCSR requires diagonal covariance, valid dimensions and nonnegative finite regularization")
	}
	if d > math.MaxInt/8/((k+7)&^7) || n > math.MaxInt/8/k {
		return fmt.Errorf("classic: gmm CSR parameters too large")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	next := GaussianMixture{cfg: m.cfg, nFeat: d}
	var labels []int
	// After validation each row has at most d entries. Equality proves
	// every coordinate is present, including any explicitly stored zeros.
	if len(x.Values)/n == d {
		view := x.gmmView()
		defer view.release()
		if k > 1 {
			var err error
			_, labels, err = x.kmeansValidated(gmmKMeansPP(view.rows, k, m.cfg.seed), 100, view.rows)
			if err != nil {
				return err
			}
		}
		if err := next.fitEM(view.rows, labels, true); err != nil {
			return err
		}
		return m.commitCSR(&next)
	}
	if k > 1 {
		var err error
		_, labels, err = x.kmeansValidated(gmmSeedsCSR(x, k, m.cfg.seed), 100, nil)
		if err != nil {
			return err
		}
	}
	next.cov, next.invCov = gmmRows(k, d), gmmRows(k, d)
	next.initParameters(k, d)
	resp := gmmRows(n, k)
	for i, r := range resp {
		if k == 1 {
			r[0] = 1
		} else {
			r[labels[i]] = 1
		}
	}
	errs := make([]error, k)
	update := func() error {
		gmmParallelCSR(x, k, k, func(lo, hi int) {
			for c := lo; c < hi; c++ {
				errs[c] = next.momentCSR(x, resp, c)
			}
		})
		for _, err := range errs {
			if err != nil {
				return err
			}
		}
		return nil
	}
	if err := update(); err != nil {
		return err
	}
	if err := next.runEM(resp, labels, func(logW []float64, out gmmOutputs) {
		next.evaluateCSR(x, logW, out)
	}, update); err != nil {
		return err
	}
	return m.commitCSR(&next)
}

func (m *GaussianMixture) commitCSR(next *GaussianMixture) error {
	for _, ll := range next.llHistory {
		if math.IsNaN(ll) || math.IsInf(ll, 0) {
			return fmt.Errorf("classic: gmm nonfinite CSR likelihood")
		}
	}
	*m = *next
	return nil
}

// Seed with the same random draws as dense k-means++. Only the selected
// rows need dense storage for the Lloyd iterations.
func gmmSeedsCSR(x CSR, k int, seed int64) [][]float64 {
	n := len(x.RowPtr) - 1
	rng := rand.New(rand.NewSource(seed))
	pick := rng.Intn(n)
	centers := gmmRows(k, x.Cols)
	dist := make([]float64, n)
	for c, center := range centers {
		q := x.row(pick)
		for a, j := range q.cols {
			center[j] = q.vals[a]
		}
		if c == k-1 {
			break
		}
		var total float64
		for i := range dist {
			if c == 0 {
				dist[i] = math.Inf(1)
			}
			row := x.row(i)
			if len(row.cols) == x.Cols && len(q.cols) == x.Cols {
				// Full rows already have matching coordinates in feature order.
				var sum float64
				for j, v := range row.vals {
					delta := q.vals[j] - v
					sum += delta * delta
				}
				dist[i] = min(dist[i], sum)
			} else {
				dist[i] = min(dist[i], csrDistance(q, row, false, dist[i]))
			}
			total += dist[i]
		}
		target := rng.Float64() * total
		var acc float64
		for i, v := range dist {
			acc += v
			if acc >= target {
				pick = i
				break
			}
		}
	}
	return centers
}

// Accumulate centered squares directly. The inverse variance buffer is
// available for the mass of rows storing each feature until finishDiag.
func (m *GaussianMixture) momentCSR(x CSR, resp [][]float64, c int) error {
	mean, v, seen := m.Means[c], m.cov[c], m.invCov[c]
	clear(mean)
	clear(v)
	clear(seen)
	var sum float64
	active := 0
	for i, r := range resp {
		w := r[c]
		if w == 0 {
			continue
		}
		sum += w
		q := x.row(i)
		active++
		for a, j := range q.cols {
			mean[j] += w * q.vals[a]
			seen[j] += w
			v[j]++ // Reuse variance storage for unweighted occurrence counts.
		}
	}
	inv := 1 / (sum + 1e-300)
	m.Weights[c] = sum / float64(len(resp))
	for j := range mean {
		mean[j] *= inv
		missing := sum - seen[j]
		// Nearly universal features can hide a tiny missing responsibility
		// in the subtraction. Recover it directly before scaling by mean².
		// Strictly increasing column indices make equal counts proof of
		// full coverage while integer counts remain exact.
		if missing < sum*1e-5 && mean[j] != 0 && (v[j] != float64(active) || uint64(active) > 1<<53) {
			missing = 0
			for i, r := range resp {
				if r[c] == 0 {
					continue
				}
				cols := x.row(i).cols
				if a := sort.SearchInts(cols, j); a == len(cols) || cols[a] != j {
					missing += r[c]
				}
			}
		}
		v[j] = missing * mean[j] * mean[j]
	}
	for i, r := range resp {
		w := r[c]
		if w == 0 {
			continue
		}
		q := x.row(i)
		for a, j := range q.cols {
			diff := q.vals[a] - mean[j]
			v[j] += w * diff * diff
		}
	}
	for j, u := range v {
		if variance := u*inv + m.cfg.regCovar; !(variance < math.Inf(1)) || math.IsInf(1/variance, 1) {
			return fmt.Errorf("classic: gmm invalid CSR variance or precision at feature %d", j)
		}
	}
	return m.finishDiag(c, inv)
}

// EvaluateCSRInto computes the same optional outputs as
// [GaussianMixture.EvaluateInto] for diagonal models fitted by Fit or
// FitCSR. The same length and non-aliasing rules apply. Combining the
// zero terms can change rounding, including labels near a tie.
func (m *GaussianMixture) EvaluateCSRInto(scores, probabilities []float64, labels []int, x CSR) error {
	if !m.fitted || m.cfg.covariance != GMMDiag || x.Cols != m.nFeat {
		return fmt.Errorf("classic: gmm EvaluateCSRInto requires a fitted diagonal model with matching width")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	n, k := len(x.RowPtr)-1, m.cfg.k
	if err := checkGMMOutputs(scores, probabilities, labels, n, k); err != nil {
		return err
	}
	if n == 0 || scores == nil && probabilities == nil && (labels == nil || k == 1) {
		clear(labels)
		return nil
	}
	out := gmmOutputs{scores: scores, probabilities: probabilities, labels: labels}
	if len(x.Values)/n == x.Cols {
		view := x.gmmView()
		defer view.release()
		m.evaluate(view.rows, nil, out)
	} else {
		m.evaluateCSR(x, make([]float64, k), out)
	}
	return nil
}

func gmmParallelCSR(x CSR, k, count int, work func(int, int)) {
	if count > 1 && len(x.RowPtr) > 768 && (len(x.Values)+len(x.RowPtr))*k >= 1<<13 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(count, work)
	} else {
		work(0, count)
	}
}

func (m *GaussianMixture) evaluateCSR(x CSR, logW []float64, out gmmOutputs) {
	k := m.cfg.k
	m.logWeights(logW)
	zero := make([]float64, k)
	for c, mu := range m.Means {
		zero[c] = gmmZeroQuad(mu, m.invCov[c])
	}
	dlog := float64(m.nFeat) * 1.8378770664093453
	panel := m.csrPanel(len(x.Values), zero, logW, dlog)
	if panel != nil {
		defer putGMMScratch(panel)
	}
	gmmParallelCSR(x, k, len(x.RowPtr)-1, func(lo, hi int) {
		sc := getGMMScratch(k, 0)
		defer putGMMScratch(sc)
		for i := lo; i < hi; i++ {
			q := x.row(i)
			if panel == nil || !gmmPanelJoint(sc.lr, panel.tile, q) {
				m.scalarJoint(sc.lr, q, zero, logW, dlog)
			}
			if !out.finishSeparated(i, sc.lr) {
				out.finish(i, sc.lr)
			}
		}
	})
}

// Pairwise summation bounds the reduction depth even for very wide
// models. Four independent accumulators handle each leaf.
func gmmZeroQuad(mu, iv []float64) float64 {
	n := len(mu)
	if n > 128 {
		mid := n / 2
		return gmmZeroQuad(mu[:mid], iv[:mid]) + gmmZeroQuad(mu[mid:], iv[mid:])
	}
	iv = iv[:n]
	var a, b, c, d float64
	j := 0
	for ; j+4 <= n; j += 4 {
		a += mu[j] * mu[j] * iv[j]
		b += mu[j+1] * mu[j+1] * iv[j+1]
		c += mu[j+2] * mu[j+2] * iv[j+2]
		d += mu[j+3] * mu[j+3] * iv[j+3]
	}
	for ; j < n; j++ {
		a += mu[j] * mu[j] * iv[j]
	}
	return (a + b) + (c + d)
}

func (m *GaussianMixture) scalarJoint(dst []float64, q csrRow, zero, logW []float64, dlog float64) {
	for c, mu := range m.Means {
		iv := m.invCov[c]
		var removed, added float64
		for a, j := range q.cols {
			u := mu[j]
			delta := q.vals[a] - u
			removed += u * u * iv[j]
			added += delta * delta * iv[j]
		}
		quad := (zero[c] - removed) + added
		// Large matching coordinates can erase small residuals. Replay
		// the centered terms in feature order without materializing a row.
		if !(quad >= zero[c]*1e-4) || math.IsInf(zero[c], 0) {
			quad = 0
			a := 0
			for j, u := range mu {
				delta := -u
				if a < len(q.cols) && q.cols[a] == j {
					delta += q.vals[a]
					a++
				}
				quad += delta * delta * iv[j]
			}
		}
		dst[c] = logW[c] + (-0.5*(dlog+quad) - m.logDetHalf[c])
	}
}

// If every runner-up exponential rounds to zero, the log density is the
// winning log joint and the probability vector is exactly one-hot.
func (out gmmOutputs) finishSeparated(i int, lr []float64) bool {
	if len(lr) < 4 || len(lr) > 8 {
		return false
	}
	first, second := math.Inf(-1), math.Inf(-1)
	winner := 0
	for c, v := range lr {
		if math.IsNaN(v) {
			return false
		}
		if v > first {
			second, first, winner = first, v, c
		} else if v > second {
			second = v
		}
	}
	if !(second-first < -746) || math.IsInf(first, 1) {
		return false
	}
	if out.scores != nil {
		out.scores[i] = first
	}
	if out.labels != nil {
		out.labels[i] = winner
	}
	var dst []float64
	if out.probabilities != nil {
		dst = out.probabilities[i*len(lr):][:len(lr)]
	} else if out.rows != nil {
		dst = out.rows[i]
	}
	if dst != nil {
		clear(dst)
		dst[winner] = 1
	}
	return true
}

// Only row headers are pooled. Never retain caller-owned values.
type gmmCSRView struct {
	rows [][]float64
}

var gmmViewPool sync.Pool

func (x CSR) gmmView() *gmmCSRView {
	n, d := len(x.RowPtr)-1, x.Cols
	v, _ := gmmViewPool.Get().(*gmmCSRView)
	if v == nil {
		v = new(gmmCSRView)
	}
	if cap(v.rows) < n {
		v.rows = make([][]float64, n)
	}
	v.rows = v.rows[:n]
	for i := range v.rows {
		v.rows[i] = x.Values[i*d:][:d:d]
	}
	return v
}

func (v *gmmCSRView) release() {
	if cap(v.rows) <= 1<<16 {
		clear(v.rows)
		gmmViewPool.Put(v)
	}
}
