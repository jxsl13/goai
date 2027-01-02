package classic

import (
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// gmmScratch is one worker's density-evaluation buffers: the per-component log-responsibility
// row, the four-wide triangular-solve scratch the full-covariance kernel jams over, and its
// single-column twin. Every element is overwritten before use.
type gmmScratch struct {
	tile []float64
	logW []float64
	lr   []float64
	y4   [4][]float64
	y    []float64
}

// gmmScratchPool recycles those sets across calls. Each fan-out allocated one set PER WORKER per
// call — twelve on a twelve-way host — which an allocation profile put at 226MB across the classic
// suite for PredictProba alone. Pooled, a steady-state predict loop allocates none.
//
// Sized on get rather than assumed, since one process can hold models of different k and nFeat.
var gmmScratchPool = sync.Pool{New: func() any { return new(gmmScratch) }}

func gmmFit(b []float64, n int) []float64 {
	if cap(b) < n {
		return make([]float64, n)
	}
	return b[:n]
}

func getGMMScratch(k, nFeat int) *gmmScratch {
	sc := gmmScratchPool.Get().(*gmmScratch)
	sc.lr = gmmFit(sc.lr, k)
	for t := range sc.y4 {
		sc.y4[t] = gmmFit(sc.y4[t], nFeat)
	}
	sc.y = gmmFit(sc.y, nFeat)
	return sc
}

func putGMMScratch(sc *gmmScratch) { gmmScratchPool.Put(sc) }

// GMMCovariance selects the shape of the per-component covariance matrix a
// [GaussianMixture] fits. A richer covariance captures more structure but has
// more free parameters to estimate, so it needs more data to stay stable.
type GMMCovariance int

const (
	// GMMDiag fits an axis-aligned covariance: each component keeps one
	// variance per feature (a diagonal Σ_k). It is the GoAI default — cheaper,
	// far better conditioned, and the usual first choice (Bishop §9.2.2).
	GMMDiag GMMCovariance = iota
	// GMMFull fits an unrestricted symmetric positive-definite covariance per
	// component, so clusters may be rotated and elongated. The Gaussian density
	// is evaluated through a Cholesky factor of Σ_k (see internal/linalg and the
	// package cholSolve helper) with a ridge εI added for numerical stability.
	GMMFull
)

// String renders the covariance type using scikit-learn's names ("diag",
// "full") so goldens and log lines line up.
func (c GMMCovariance) String() string {
	switch c {
	case GMMDiag:
		return "diag"
	case GMMFull:
		return "full"
	default:
		return fmt.Sprintf("GMMCovariance(%d)", int(c))
	}
}

// GMMOption configures a [GaussianMixture]. Options are prefixed WithGMM* to
// keep the estimator's configuration namespace distinct from the other classic
// models. Pass any number of them to [NewGaussianMixture].
type GMMOption func(*gmmConfig)

type gmmConfig struct {
	k          int           // number of mixture components K
	covariance GMMCovariance // per-component covariance shape
	maxIter    int           // EM iteration cap
	tol        float64       // convergence tol on the mean log-likelihood change
	regCovar   float64       // ridge ε added to the covariance diagonal
	seed       int64         // RNG seed for the deterministic k-means++ init
}

func defaultGMMConfig() gmmConfig {
	return gmmConfig{
		k:          1,
		covariance: GMMDiag,
		maxIter:    100,
		tol:        1e-3,
		regCovar:   1e-6,
		seed:       0,
	}
}

// WithGMMComponents sets the number of mixture components K (default 1). K must
// be ≥ 1 and ≤ the number of samples.
func WithGMMComponents(k int) GMMOption { return func(c *gmmConfig) { c.k = k } }

// WithGMMCovariance selects the covariance shape (default [GMMDiag]).
func WithGMMCovariance(t GMMCovariance) GMMOption { return func(c *gmmConfig) { c.covariance = t } }

// WithGMMMaxIter caps the number of EM iterations (default 100). EM stops early
// once the mean log-likelihood improves by less than the tolerance.
func WithGMMMaxIter(n int) GMMOption { return func(c *gmmConfig) { c.maxIter = n } }

// WithGMMTol sets the convergence tolerance on the change in mean log-likelihood
// between iterations (default 1e-3, matching sklearn's tol).
func WithGMMTol(tol float64) GMMOption { return func(c *gmmConfig) { c.tol = tol } }

// WithGMMRegCovar sets the non-negative ridge ε added to every covariance
// diagonal for numerical stability (default 1e-6, matching sklearn's
// reg_covar). It keeps Σ_k positive definite when a component collapses onto a
// few near-coincident points.
func WithGMMRegCovar(eps float64) GMMOption { return func(c *gmmConfig) { c.regCovar = eps } }

// WithGMMSeed sets the RNG seed for the deterministic k-means++ initialization
// (default 0). Fixing it makes a fit fully reproducible.
func WithGMMSeed(s int64) GMMOption { return func(c *gmmConfig) { c.seed = s } }

// GaussianMixture is a Gaussian mixture model fit by the Expectation-
// Maximization (EM) algorithm. It models the data as drawn from K Gaussian
// components,
//
//	p(x) = Σ_k π_k · N(x; μ_k, Σ_k),
//
// with mixing weights π_k (summing to 1), means μ_k and covariances Σ_k. EM
// alternates two steps that never decrease the data log-likelihood (Dempster,
// Laird & Rubin, "Maximum Likelihood from Incomplete Data via the EM
// Algorithm", J. Royal Statistical Society B, 39(1):1–38, 1977):
//
//	E-step: responsibilities r_{nk} = π_k N(x_n;μ_k,Σ_k) / Σ_j π_j N(x_n;μ_j,Σ_j)
//	M-step: π_k = Σ_n r_{nk} / n,  μ_k = Σ_n r_{nk} x_n / Σ_n r_{nk},
//	        Σ_k = Σ_n r_{nk} (x_n−μ_k)(x_n−μ_k)ᵀ / Σ_n r_{nk}  (+ εI)
//
// iterating until the mean log-likelihood stops improving (or WithGMMMaxIter is
// reached). The responsibilities are computed in the log domain with a
// log-sum-exp normalization, so the fit is numerically stable even when
// components are far apart.
//
// # For AI practitioners
//
// GaussianMixture is soft/probabilistic clustering: unlike [KMeans] it returns
// per-point cluster *probabilities* ([GaussianMixture.PredictProba]) and a
// proper density ([GaussianMixture.ScoreSamples]), and it can fit elongated,
// correlated clusters with [GMMFull]. Construct with [NewGaussianMixture] and
// WithGMM* options, then [GaussianMixture.Fit], then Predict/PredictProba/
// ScoreSamples. Initialization is a deterministic seeded k-means++ followed by a
// few Lloyd iterations (the same warm start scikit-learn uses), so results are
// reproducible. Because EM finds a *local* optimum, the fit depends on the
// initialization; fixing [WithGMMSeed] pins it. The fitted [GaussianMixture.Weights]
// and [GaussianMixture.Means] are exported; per-component covariances are read via
// [GaussianMixture.Covariance].
//
// # For everyone else
//
// A Gaussian mixture explains a cloud of points as a blend of a few bell-shaped
// blobs, each with its own center, spread and share of the data. Fitting it
// discovers where those blobs sit and how much each point belongs to each one —
// so instead of a hard "this point is in group 2" you get "70% group 2, 30%
// group 1". That soft membership, and the fact that the blobs can be stretched
// and tilted, is what sets it apart from plain k-means.
type GaussianMixture struct {
	cfg gmmConfig

	// Weights holds the fitted mixing weights π_k, one per component, summing
	// to 1. It is nil until Fit succeeds.
	Weights []float64
	// Means holds the fitted component means μ_k as [K][d] rows. It is nil
	// until Fit succeeds.
	Means [][]float64

	// covariances holds Σ_k. For GMMDiag, cov[k] is the length-d vector of
	// per-feature variances; for GMMFull it is the flattened d×d matrix.
	cov [][]float64
	// chol caches, per component, the lower-Cholesky factor of Σ_k (GMMFull)
	// used by the density, together with logDetPrec = −Σ log L_ii (half the log
	// determinant of the precision). For GMMDiag chol is unused.
	chol        [][][]float64
	invCholDiag [][]float64 // GMMFull only: per component 1/L_k[i][i], so the triangular solve multiplies
	logDetHalf  []float64   // per component: 0.5·log|Σ_k| (density normaliser)
	invCov      [][]float64 // GMMDiag only: per component 1/Σ_k[j], so logGaussian multiplies instead of dividing

	nFeat  int
	fitted bool

	// llHistory records the mean log-likelihood after each EM iteration; it
	// underpins the monotonicity invariant (§V) and is inspected by the tests.
	llHistory []float64
	converged bool
	nIter     int
}

// NewGaussianMixture constructs an unfitted Gaussian mixture model with the
// given options (defaults: K=1, diagonal covariance, maxIter=100, tol=1e-3,
// regCovar=1e-6, seed=0).
func NewGaussianMixture(opts ...GMMOption) *GaussianMixture {
	cfg := defaultGMMConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &GaussianMixture{cfg: cfg}
}

// Covariance returns the fitted covariance matrix Σ_k of component k as a fresh
// d×d slice, expanding the diagonal form to a full matrix when the model was
// fit with [GMMDiag]. It panics if the model is unfitted or k is out of range.
func (m *GaussianMixture) Covariance(k int) [][]float64 {
	if !m.fitted {
		panic("classic: GaussianMixture.Covariance before Fit")
	}
	if k < 0 || k >= m.cfg.k {
		panic(fmt.Sprintf("classic: component %d out of range [0,%d)", k, m.cfg.k))
	}
	d := m.nFeat
	out := gmmRows(d, d)
	if m.cfg.covariance == GMMDiag {
		for j := range d {
			out[j][j] = m.cov[k][j]
		}
		return out
	}
	// Row i of the packed covariance is the contiguous run [i*d, (i+1)*d) (PS1008). out rows are
	// freshly allocated above and m.cov[k] is the model's own storage, so they never alias.
	for i := range d {
		copy(out[i], m.cov[k][i*d:i*d+d])
	}
	return out
}

// Fit runs EM on X[n][d] until convergence or the iteration cap. It returns an
// error on empty, ragged, or too-small input (K samples are required), on a
// negative regularization, or if a covariance becomes non-positive-definite
// despite the ridge (raise WithGMMRegCovar).
//
//perfscan:ignore PS3058 Fit is one-time training entry; scratch already pooled+slab'd
func (m *GaussianMixture) Fit(x [][]float64) error {
	n := len(x)
	k := m.cfg.k
	if n == 0 {
		return fmt.Errorf("classic: gmm needs at least one sample")
	}
	if k < 1 {
		return fmt.Errorf("classic: gmm components must be ≥ 1, got %d", k)
	}
	if k > n {
		return fmt.Errorf("classic: gmm components %d exceeds samples %d", k, n)
	}
	if m.cfg.regCovar < 0 {
		return fmt.Errorf("classic: gmm regCovar must be ≥ 0, got %g", m.cfg.regCovar)
	}
	d := len(x[0])
	if d == 0 {
		return fmt.Errorf("classic: gmm needs ≥1 feature")
	}
	for _, row := range x {
		if len(row) != d {
			return fmt.Errorf("classic: gmm ragged X")
		}
	}
	m.nFeat = d

	// --- initialization: seeded k-means++ warm start (like sklearn) -------
	var labels []int
	if k > 1 {
		initCenters := gmmKMeansPP(x, k, m.cfg.seed)
		var err error
		_, labels, err = KMeans(x, initCenters, 100)
		if err != nil {
			return err
		}
	}
	return m.fitEM(x, labels, false)
}

// fitEM shares the dense kernels with fully populated CSR input.
func (m *GaussianMixture) fitEM(x [][]float64, labels []int, strictDiag bool) error {
	n, d, k := len(x), m.nFeat, m.cfg.k
	m.initParameters(k, d)
	var centered [][]float64
	if m.cfg.covariance == GMMDiag {
		m.cov = gmmRows(k, d)
		m.invCov = gmmRows(k, d)
	} else {
		m.cov = gmmRows(k, d*d)
		m.invCholDiag = gmmRows(k, d)
		m.chol = make([][][]float64, k)
		for c := range k {
			m.chol[c] = gmmRows(d, d)
		}
		centered = gmmRows(k, 4*((d+3)&^3))
	}
	errs := make([]error, k)
	// One disjoint, capacity-capped row per sample, reused across EM steps.
	resp := gmmRows(n, k)
	groups := newGMMGroups(x, k)
	var initial *gmmGroups
	if groups != nil {
		defer groups.release()
		initial = groups.initial(x, resp, labels)
	} else {
		for i := range resp {
			if k == 1 {
				resp[i][0] = 1
			} else {
				resp[i][labels[i]] = 1
			}
		}
	}
	update := func(g *gmmGroups) error {
		if err := m.mStepGroups(x, resp, centered, errs, g); err != nil {
			return err
		}
		if strictDiag {
			for c, row := range m.cov {
				for j, v := range row {
					if !(v < math.Inf(1)) || math.IsInf(m.invCov[c][j], 1) {
						return fmt.Errorf("classic: gmm invalid CSR variance or precision at feature %d", j)
					}
				}
			}
		}
		return nil
	}
	if err := update(initial); err != nil {
		return err
	}

	return m.runEM(resp, labels, func(logW []float64, out gmmOutputs) {
		m.evaluate(x, logW, out)
	}, func() error {
		return update(groups.active(x, resp))
	})
}

func (m *GaussianMixture) initParameters(k, d int) {
	m.Weights = make([]float64, k)
	// Fit owns fresh parameter storage. Each M-step overwrites it after
	// the preceding E-step has finished reading every component.
	m.Means = gmmRows(k, d)
	m.logDetHalf = make([]float64, k)
}

func (m *GaussianMixture) runEM(resp [][]float64, labels []int, evaluate func([]float64, gmmOutputs), update func() error) error {
	n, k := len(resp), m.cfg.k
	// --- EM iterations ----------------------------------------------------
	m.llHistory = m.llHistory[:0]
	prevLL := math.Inf(-1)
	m.converged = false
	logW := make([]float64, k)
	ll := make([]float64, n)
	for iter := 1; iter <= m.cfg.maxIter; iter++ {
		evaluate(logW, gmmOutputs{scores: ll, rows: resp})
		// Keep the reduction in input order, independent of worker count.
		var total float64
		for _, v := range ll {
			total += v
		}
		meanLL := total / float64(n)
		m.llHistory = append(m.llHistory, meanLL)
		m.nIter = iter
		// If the initial hard assignments survive the first E-step
		// exactly, another deterministic M-step would reproduce the same
		// parameters. Preserve the ordinary convergence test and history.
		if iter == 1 && m.cfg.maxIter >= 2 && m.cfg.tol > 0 && !math.IsInf(meanLL, 0) && !math.IsNaN(meanLL) && sameHardAssignments(resp, labels) {
			m.llHistory = append(m.llHistory, meanLL)
			m.nIter = 2
			m.converged = true
			break
		}
		if err := update(); err != nil {
			return err
		}
		if iter > 1 && math.Abs(meanLL-prevLL) < m.cfg.tol {
			m.converged = true
			break
		}
		prevLL = meanLL
	}
	m.fitted = true
	return nil
}

// gmmOutputs can target the training rows or the caller's flat buffer.
type gmmOutputs struct {
	scores        []float64
	rows          [][]float64
	probabilities []float64
	labels        []int
}

// Weights are public. Read them once per call, even on a scratch hit.
func (m *GaussianMixture) logWeights(dst []float64) {
	for c := range dst {
		dst[c] = math.Log(m.Weights[c])
	}
}

// Reuse exact duplicates only during prediction. EM keeps its original
// sample count and responsibility matrix. Scatter backwards so each
// compact result survives until its last use.
func (m *GaussianMixture) evaluatePrediction(x [][]float64, out gmmOutputs) {
	var b *queryBatch
	if m.cfg.covariance != GMMDiag || m.cfg.k*m.nFeat >= 32 {
		b = compactQueries(x)
	}
	if b == nil {
		m.evaluate(x, nil, out)
		return
	}
	m.evaluate(b.rows, nil, out)
	k := m.cfg.k
	for i := len(b.index) - 1; i >= 0; i-- {
		j := b.index[i]
		if out.labels != nil {
			out.labels[i] = out.labels[j]
		}
		if out.scores != nil {
			out.scores[i] = out.scores[j]
		}
		if out.rows != nil {
			copy(out.rows[i], out.rows[j])
		}
		if out.probabilities != nil {
			copy(out.probabilities[i*k:][:k], out.probabilities[j*k:][:k])
		}
	}
	b.release()
}

// Evaluate all requested outputs in one density pass. A serial call can
// borrow the worker's log weights. Parallel evaluation shares one copy.
func (m *GaussianMixture) evaluate(x [][]float64, logW []float64, out gmmOutputs) {
	k := m.cfg.k
	workPerRow := m.nFeat * k
	if m.cfg.covariance != GMMDiag {
		workPerRow *= m.nFeat
	}
	if len(x) < 32 || len(x)*workPerRow < 1<<15 || runtime.GOMAXPROCS(0) == 1 {
		m.evaluateRange(x, 0, len(x), nil, out)
		return
	}
	if logW == nil {
		logW = make([]float64, k)
	}
	m.logWeights(logW)
	parallel.Rows((len(x)+7)/8, func(lo, hi int) { m.evaluateRange(x, 8*lo, min(8*hi, len(x)), logW, out) })
}

func (m *GaussianMixture) evaluateRange(x [][]float64, lo, hi int, logW []float64, out gmmOutputs) {
	k := m.cfg.k
	sc := getGMMScratch(k, m.nFeat)
	defer putGMMScratch(sc)
	if logW == nil {
		sc.logW = gmmFit(sc.logW, k)
		logW = sc.logW
		m.logWeights(logW)
	}
	finish := out.finish
	i := m.evaluateBlocks(x, lo, hi, logW, sc, finish)
	lr := sc.lr
	for ; i < hi; i++ {
		if m.cfg.covariance == GMMDiag {
			m.logGaussianDiagBatch(x[i], lr)
		} else {
			m.logGaussianFullBatch(x[i], lr, sc.y4, sc.y)
		}
		for c := range k {
			lr[c] = logW[c] + lr[c]
		}
		finish(i, lr)
	}
}

func (out gmmOutputs) finish(i int, lr []float64) {
	k := len(lr)
	var dst []float64
	switch {
	case out.rows != nil:
		dst = out.rows[i]
	case out.probabilities != nil:
		dst = out.probabilities[i*k:][:k]
	case out.labels != nil:
		if out.scores == nil {
			out.labels[i] = gmmLabel(lr)
			return
		}
		// The normalized row is needed only until the label is chosen.
		dst = lr
	}
	norm := gmmNormalize(dst, lr, out.scores != nil)
	if out.scores != nil {
		out.scores[i] = norm
	}
	if out.labels != nil {
		out.labels[i] = gmmArgmax(dst)
	}
}

// Ordering by log probability saves exponentiation. Near ties can round
// to the same normalized probability, so resolve those with the exact
// same operations and first-maximum rule as PredictProba.
func gmmLabel(lr []float64) int {
	best := 0
	first, second := math.Inf(-1), math.Inf(-1)
	for c, v := range lr {
		if math.IsNaN(v) {
			return 0
		}
		if v > first {
			second, first, best = first, v, c
		} else if v > second {
			second = v
		}
	}
	if first-second > 1e-10 && !math.IsInf(first, 1) {
		return best
	}
	gmmNormalize(lr, lr, false)
	return gmmArgmax(lr)
}

func gmmArgmax(lr []float64) int {
	best := 0
	for c, v := range lr {
		if v > lr[best] {
			best = c
		}
	}
	return best
}

func gmmRows(n, d int) [][]float64 {
	rows := make([][]float64, n)
	data := make([]float64, n*d)
	for i := range rows {
		rows[i] = data[i*d : (i+1)*d : (i+1)*d]
	}
	return rows
}

func (m *GaussianMixture) mStep(x, resp, centered [][]float64, errs []error) error {
	return m.mStepGroups(x, resp, centered, errs, nil)
}

// Each component has independent means and covariance, so a worker can
// finish both before the next barrier. Within a component every sum still
// follows input order. The first failing component wins, in index order.
func (m *GaussianMixture) mStepGroups(x, resp, centered [][]float64, errs []error, groups *gmmGroups) error {
	n, d, k := len(x), m.nFeat, m.cfg.k
	work := func(lo, hi int) {
		for c := lo; c < hi; c++ {
			samples, weights := x, resp
			if groups != nil {
				start, end := groups.offsets[c], groups.offsets[c+1]
				samples, weights = groups.rows[start:end], groups.weights[start:end]
			}
			mean := m.Means[c]
			clear(mean)
			sum := gmmMoment(mean, nil, samples, weights, c)
			inv := 1 / (sum + 1e-300)
			for j := range mean {
				mean[j] *= inv
			}
			m.Weights[c] = sum / float64(n)
			clear(m.cov[c])
			if m.cfg.covariance == GMMDiag {
				errs[c] = m.updateDiag(samples, weights, c, inv)
			} else {
				errs[c] = m.updateFull(samples, weights, c, inv, centered[c])
			}
		}
	}
	size := n * d * k
	if centered != nil {
		size *= d
	}
	if size < 1<<14 || runtime.GOMAXPROCS(0) == 1 || k == 1 {
		work(0, k)
	} else {
		parallel.Rows(k, work)
	}
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

func (m *GaussianMixture) updateDiag(x, resp [][]float64, c int, inv float64) error {
	v := m.cov[c]
	mean := m.Means[c][:len(v)]
	gmmMoment(v, mean, x, resp, c)
	return m.finishDiag(c, inv)
}

func (m *GaussianMixture) finishDiag(c int, inv float64) error {
	v, iv := m.cov[c], m.invCov[c]
	var half float64
	for j := range v {
		v[j] = v[j]*inv + m.cfg.regCovar
		if v[j] <= 0 {
			return fmt.Errorf("classic: gmm component %d variance %g non-positive (raise regCovar)", c, v[j])
		}
		half += 0.5 * math.Log(v[j])
		iv[j] = 1 / v[j]
	}
	m.logDetHalf[c] = half
	return nil
}

func (m *GaussianMixture) updateFull(x, resp [][]float64, c int, inv float64, cen []float64) error {
	s, d := m.cov[c], m.nFeat
	stride := (d + 3) &^ 3
	// Each successive group of four packed rows is four entries
	// shorter. Verify the padded triangle fits in the covariance slab.
	groups := d / 4
	packed := d*stride - 4*(2*groups*(groups-1)+groups*(d%4))
	if !m.tiledCovariance(x, resp, c) {
		if d >= 12 && packed <= len(s) && len(cen) >= 4*stride {
			m.packedCovariance(x, resp, c, cen, stride)
		} else {
			m.smallCovariance(x, resp, c, cen)
		}
	}
	for a := range d {
		for b := 0; b < a; b++ {
			s[a*d+b] *= inv
			s[b*d+a] = s[a*d+b]
		}
		// Preserve the separate rounding before regularization.
		s[a*d+a] = float64(s[a*d+a] * inv)
		s[a*d+a] += m.cfg.regCovar
	}
	l := m.chol[c]
	half, err := gmmCholesky(s, l)
	if err != nil {
		return fmt.Errorf("classic: gmm component %d covariance not positive definite (raise regCovar): %w", c, err)
	}
	for j := range d {
		m.invCholDiag[c][j] = 1 / l[j][j]
	}
	m.logDetHalf[c] = half
	return nil
}

func (m *GaussianMixture) smallCovariance(x, resp [][]float64, c int, cen []float64) {
	s, mean, d := m.cov[c], m.Means[c], m.nFeat
	// Accumulate just the lower triangle in sample order. Mirror the
	// normalized result for the public covariance accessor.
	// Reuse a covariance row across four samples, preserving each
	// element's original sequence of multiply-adds.
	i := 0
	a, b, u, v := cen[:d], cen[d:2*d], cen[2*d:3*d], cen[3*d:4*d]
	for ; i+4 <= len(x); i += 4 {
		r0, r1, r2, r3 := resp[i][c], resp[i+1][c], resp[i+2][c], resp[i+3][c]
		x0, x1, x2, x3 := x[i][:d], x[i+1][:d], x[i+2][:d], x[i+3][:d]
		for j, m := range mean[:d] {
			a[j] = x0[j] - m
			b[j] = x1[j] - m
			u[j] = x2[j] - m
			v[j] = x3[j] - m
		}
		for j := range d {
			s0, s1, s2, s3 := r0*a[j], r1*b[j], r2*u[j], r3*v[j]
			row := s[j*d : j*d+j+1]
			for l, val := range row {
				val += s0 * a[l]
				val += s1 * b[l]
				val += s2 * u[l]
				row[l] = val + s3*v[l]
			}
		}
	}
	for ; i < len(x); i++ {
		r := resp[i][c]
		for j := range a {
			a[j] = x[i][j] - mean[j]
		}
		for j, value := range a {
			scale := r * value
			row := s[j*d : j*d+j+1]
			for l := range row {
				row[l] += scale * a[l]
			}
		}
	}
}

// logGaussian returns log N(x; μ_c, Σ_c) for component c.
func (m *GaussianMixture) logGaussian(x []float64, c int, y []float64) (float64, error) {
	d := m.nFeat
	const log2pi = 1.8378770664093453 // log(2π)
	if m.cfg.covariance == GMMDiag {
		mc, ivc := m.Means[c], m.invCov[c] // hoist the component slices out of the j-loop
		var quad float64
		//perfscan:ignore PS3010 single-component fallback; diag batch path is 4-wide jammed
		for j := 0; j < d; j++ {
			dv := x[j] - mc[j]
			quad += dv * dv * ivc[j]
		}
		return -0.5*(float64(d)*log2pi+quad) - m.logDetHalf[c], nil
	}
	// full: solve L y = (x−μ), Mahalanobis = ‖y‖². y is a caller-owned scratch (len ≥ d;
	// per-worker when parallel) and multiplies the cached 1/L[i][i].
	l, id := m.chol[c], m.invCholDiag[c]
	for i := range d {
		s := x[i] - m.Means[c][i]
		for j := range i {
			//perfscan:ignore PS3016 single-component solve fallback; batch path ranges hoisted rows
			s -= l[i][j] * y[j]
		}
		y[i] = s * id[i]
	}
	var quad float64
	//perfscan:ignore PS3010 single-component fallback; batch path 4 independent partials
	for i := range d {
		quad += y[i] * y[i]
	}
	return -0.5*(float64(d)*log2pi+quad) - m.logDetHalf[c], nil
}

// logGaussianFullBatch fills ld[c] = log N(x; μ_c, Σ_c) for all k components
// (full-covariance). The triangular solve L_c·y_c = x−μ_c and its Mahalanobis
// ‖y_c‖² are unroll-and-jammed by 4 over the invariant component index: x[i] is
// loaded once and the four independent solves each run their own s_c accumulator,
// so the loop-carried FSUB latency chain of the per-component logGaussian becomes
// four throughput-bound chains. Each component keeps its OWN L_c/μ_c/y_c.
//
// Bit-identical to k calls of logGaussian's full branch: within a component the
// solve subtracts l_c[i][j]·y_c[j] in the same ascending j order, y_c[i]=s·id_c[i]
// is unchanged, quad accumulates y_c[i]² in the same ascending i order, and the
// final -0.5·(d·log2π+quad) − logDetHalf op sequence is untouched.
func (m *GaussianMixture) logGaussianFullBatch(x []float64, ld []float64, y4 [4][]float64, y []float64) {
	d := m.nFeat
	k := m.cfg.k
	const log2pi = 1.8378770664093453
	dlog2pi := float64(d) * log2pi
	c := 0
	//perfscan:ignore PS3076 4-wide main + 2-wide tail already sweep-tuned for small k
	for ; c+4 <= k; c += 4 {
		l0, l1, l2, l3 := m.chol[c], m.chol[c+1], m.chol[c+2], m.chol[c+3]
		id0, id1, id2, id3 := m.invCholDiag[c], m.invCholDiag[c+1], m.invCholDiag[c+2], m.invCholDiag[c+3]
		mu0, mu1, mu2, mu3 := m.Means[c], m.Means[c+1], m.Means[c+2], m.Means[c+3]
		y0, y1, y2, y3 := y4[0], y4[1], y4[2], y4[3]
		for i := range d {
			xi := x[i]
			s0 := xi - mu0[i]
			s1 := xi - mu1[i]
			s2 := xi - mu2[i]
			s3 := xi - mu3[i]
			// Cut all eight operands to ONE length so the range proves every index. Indexing them
			// directly left two checks on each of the four terms — eight in an O(d^2) loop — and
			// the damage was not the checks themselves but the register pressure they created:
			// eight loop-invariant lengths stayed live at once, which spilled the induction
			// variable and forced a slice pointer to be reloaded every iteration. Bit-identical:
			// range visits the same j in the same ascending order over the same operands, into the
			// same four separate accumulators.
			l0i := l0[i][:i]
			w := len(l0i)
			l1i, l2i, l3i := l1[i][:w], l2[i][:w], l3[i][:w]
			yy0, yy1, yy2, yy3 := y0[:w], y1[:w], y2[:w], y3[:w]
			for j := range l0i {
				s0 -= l0i[j] * yy0[j]
				s1 -= l1i[j] * yy1[j]
				s2 -= l2i[j] * yy2[j]
				s3 -= l3i[j] * yy3[j]
			}
			y0[i] = s0 * id0[i]
			y1[i] = s1 * id1[i]
			y2[i] = s2 * id2[i]
			y3[i] = s3 * id3[i]
		}
		var q0, q1, q2, q3 float64
		//perfscan:ignore PS3010 already 4 independent partial accumulators q0-q3
		for i := range d {
			q0 += y0[i] * y0[i]
			q1 += y1[i] * y1[i]
			q2 += y2[i] * y2[i]
			q3 += y3[i] * y3[i]
		}
		ld[c] = -0.5*(dlog2pi+q0) - m.logDetHalf[c]
		ld[c+1] = -0.5*(dlog2pi+q1) - m.logDetHalf[c+1]
		ld[c+2] = -0.5*(dlog2pi+q2) - m.logDetHalf[c+2]
		ld[c+3] = -0.5*(dlog2pi+q3) - m.logDetHalf[c+3]
	}
	// A 2-WIDE JAM before the scalar tail. The 4-jam leaves k%4 components to the per-component
	// logGaussian, which redoes the whole forward substitution with a single accumulator — and
	// k%4 is 2 or 3 for exactly the small component counts this estimator is usually run with.
	// BenchmarkGMMFitFull uses k=6, so TWO of its six components took the unjammed path on every
	// sample of every iteration, which is why a profile showed logGaussian at 20% flat while the
	// batch kernel it is supposed to have replaced sat at 24%.
	//
	// Bit-identical to two logGaussian calls by the same argument the 4-jam rests on: each
	// component keeps its OWN y and its own quad accumulator, summing j in the same ascending
	// order over the same terms, and the closing expression is the identical
	// -0.5*(dlog2pi+q) - logDetHalf sequence with the -0.5 left undistributed.
	if c+2 <= k {
		l0, l1 := m.chol[c], m.chol[c+1]
		id0, id1 := m.invCholDiag[c], m.invCholDiag[c+1]
		mu0, mu1 := m.Means[c], m.Means[c+1]
		y0, y1 := y4[0], y4[1]
		for i := range d {
			xi := x[i]
			s0 := xi - mu0[i]
			s1 := xi - mu1[i]
			// Same treatment as the 4-jam arm above; see the comment there.
			l0i := l0[i][:i]
			w := len(l0i)
			l1i := l1[i][:w]
			yy0, yy1 := y0[:w], y1[:w]
			for j := range l0i {
				s0 -= l0i[j] * yy0[j]
				s1 -= l1i[j] * yy1[j]
			}
			y0[i] = s0 * id0[i]
			y1[i] = s1 * id1[i]
		}
		var q0, q1 float64
		//perfscan:ignore PS3010 2-wide tail jam already has 2 independent partials
		for i := range d {
			q0 += y0[i] * y0[i]
			q1 += y1[i] * y1[i]
		}
		ld[c] = -0.5*(dlog2pi+q0) - m.logDetHalf[c]
		ld[c+1] = -0.5*(dlog2pi+q1) - m.logDetHalf[c+1]
		c += 2
	}
	for ; c < k; c++ {
		ld[c], _ = m.logGaussian(x, c, y)
	}
}

// logGaussianDiagBatch fills ld[c] = log N(x; μ_c, Σ_c) for all k components at
// once (diagonal-covariance only). The Mahalanobis accumulation is unroll-and-
// jammed by 4 over the component index: x[j] is loaded once and reused across 4
// components, and 4 independent quad accumulators break the single-accumulator
// FADD latency chain of the per-component logGaussian (whose quad += dv·dv·ivc is
// a loop-carried dependency). The activation x is invariant across components,
// which is exactly the reuse the jam exploits.
//
// Bit-identical to k calls of logGaussian's diag branch: each component keeps its
// OWN accumulator summing j in the same ascending order over the same dv·dv·ivc[j]
// terms, and the final expression is the identical -0.5·(d·log2π + quad) - logDetHalf
// op sequence (the -0.5 is NOT distributed over the sum, which would re-round).
func (m *GaussianMixture) logGaussianDiagBatch(x []float64, ld []float64) {
	d := m.nFeat
	k := m.cfg.k
	const log2pi = 1.8378770664093453
	dlog2pi := float64(d) * log2pi
	c := 0
	//perfscan:ignore PS3076 4-wide jam (already swept), not fixed-at-two
	for ; c+4 <= k; c += 4 {
		m0, m1, m2, m3 := m.Means[c], m.Means[c+1], m.Means[c+2], m.Means[c+3]
		v0, v1, v2, v3 := m.invCov[c], m.invCov[c+1], m.invCov[c+2], m.invCov[c+3]
		var q0, q1, q2, q3 float64
		//perfscan:ignore PS3010 already 4 independent partials q0-q3 in diag batch
		for j := 0; j < d; j++ {
			xj := x[j]
			a0 := xj - m0[j]
			a1 := xj - m1[j]
			a2 := xj - m2[j]
			a3 := xj - m3[j]
			q0 += a0 * a0 * v0[j]
			q1 += a1 * a1 * v1[j]
			q2 += a2 * a2 * v2[j]
			q3 += a3 * a3 * v3[j]
		}
		ld[c] = -0.5*(dlog2pi+q0) - m.logDetHalf[c]
		ld[c+1] = -0.5*(dlog2pi+q1) - m.logDetHalf[c+1]
		ld[c+2] = -0.5*(dlog2pi+q2) - m.logDetHalf[c+2]
		ld[c+3] = -0.5*(dlog2pi+q3) - m.logDetHalf[c+3]
	}
	for ; c < k; c++ {
		mc, ivc := m.Means[c], m.invCov[c]
		var quad float64
		//perfscan:ignore PS3010 scalar tail (k%4); diag batch path 4-wide
		for j := 0; j < d; j++ {
			dv := x[j] - mc[j]
			quad += dv * dv * ivc[j]
		}
		ld[c] = -0.5*(dlog2pi+quad) - m.logDetHalf[c]
	}
}

// EvaluateInto computes [GaussianMixture.ScoreSamples], [GaussianMixture.PredictProba]
// and [GaussianMixture.Predict] in one pass. Pass nil for any unwanted
// output. Scores and labels have one entry per input row. Probabilities
// have len(x)*len(m.Weights) entries in row-major component order.
// The destinations must be disjoint from one another, the input and the
// model. Validation errors leave all destinations unchanged.
func (m *GaussianMixture) EvaluateInto(scores, probabilities []float64, labels []int, x [][]float64) error {
	if err := m.validatePrediction(x, "EvaluateInto"); err != nil {
		return err
	}
	if err := checkGMMOutputs(scores, probabilities, labels, len(x), m.cfg.k); err != nil {
		return err
	}
	if scores == nil && probabilities == nil {
		if labels == nil {
			return nil
		}
		if m.cfg.k == 1 {
			clear(labels)
			return nil
		}
	}
	m.evaluatePrediction(x, gmmOutputs{scores: scores, probabilities: probabilities, labels: labels})
	return nil
}

func checkGMMOutputs(scores, probabilities []float64, labels []int, n, k int) error {
	if scores != nil && len(scores) != n {
		return fmt.Errorf("classic: gmm EvaluateInto scores length %d, want %d", len(scores), n)
	}
	if labels != nil && len(labels) != n {
		return fmt.Errorf("classic: gmm EvaluateInto labels length %d, want %d", len(labels), n)
	}
	if probabilities != nil && (len(probabilities)%k != 0 || len(probabilities)/k != n) {
		return fmt.Errorf("classic: gmm EvaluateInto needs %d rows of %d probabilities", n, k)
	}
	return nil
}

// ScoreSamples returns the per-sample log-likelihood log p(x_n) for each row of
// X, matching sklearn's score_samples. It returns an error before Fit or
// on a feature-count mismatch.
func (m *GaussianMixture) ScoreSamples(x [][]float64) ([]float64, error) {
	if err := m.validatePrediction(x, "ScoreSamples"); err != nil {
		return nil, err
	}
	out := make([]float64, len(x))
	m.evaluatePrediction(x, gmmOutputs{scores: out})
	return out, nil
}

// Score returns the mean per-sample log-likelihood over X (sklearn's score).
func (m *GaussianMixture) Score(x [][]float64) (float64, error) {
	ss, err := m.ScoreSamples(x)
	if err != nil {
		return 0, err
	}
	var s float64
	for _, v := range ss {
		s += v
	}
	return s / float64(len(ss)), nil
}

// PredictProba returns the responsibilities r_{nk} — the posterior probability
// that each sample belongs to each component — as an [n][K] matrix. It errors
// on a feature-count mismatch or before Fit.
func (m *GaussianMixture) PredictProba(x [][]float64) ([][]float64, error) {
	if err := m.validatePrediction(x, "PredictProba"); err != nil {
		return nil, err
	}
	k := m.cfg.k
	out := gmmRows(len(x), k)
	m.evaluatePrediction(x, gmmOutputs{rows: out})
	return out, nil
}

func (m *GaussianMixture) validatePrediction(x [][]float64, method string) error {
	if !m.fitted {
		return fmt.Errorf("classic: gmm %s before Fit", method)
	}
	for _, row := range x {
		if len(row) != m.nFeat {
			return fmt.Errorf("classic: gmm %s feature mismatch: got %d want %d", method, len(row), m.nFeat)
		}
	}
	return nil
}

// Predict assigns each sample to the component with the highest responsibility
// (a hard label in [0,K)). Ties go to the lowest component index. It errors on
// a feature-count mismatch or before Fit.
func (m *GaussianMixture) Predict(x [][]float64) ([]int, error) {
	if err := m.validatePrediction(x, "Predict"); err != nil {
		return nil, err
	}
	out := make([]int, len(x))
	if m.cfg.k == 1 {
		return out, nil
	}
	m.evaluatePrediction(x, gmmOutputs{labels: out})
	return out, nil
}

// --- helpers (gmm-prefixed to avoid collisions in the classic package) ----

// gmmCholesky factors the flattened d×d symmetric positive-definite matrix a
// into its lower-triangular Cholesky factor L (a = L·Lᵀ), returning L and
// 0.5·log|a| = Σ log L_ii. It mirrors the package cholSolve factorization but
// also yields the log-determinant the Gaussian normaliser needs.
func gmmCholesky(a []float64, l [][]float64) (float64, error) {
	d := len(l)
	var half float64
	//perfscan:ignore PS3034 Cholesky inherently serial (triangular dep); already per-component parallel
	for i := range d {
		row := l[i][:i+1]
		j := 0
		// Four off-diagonal entries share the same prefix of this row.
		// Apply the short dependent corner in column order before division.
		for ; j+4 <= i; j += 4 {
			p := a[i*d+j:][:4]
			x, y, z, w := p[0], p[1], p[2], p[3]
			r0, r1, r2, r3 := l[j][:j+1], l[j+1][:j+2], l[j+2][:j+3], l[j+3][:j+4]
			for h, v := range row[:j] {
				x -= v * r0[h]
				y -= v * r1[h]
				z -= v * r2[h]
				w -= v * r3[h]
			}
			row[j] = x / r0[j]
			y -= row[j] * r1[j]
			z -= row[j] * r2[j]
			w -= row[j] * r3[j]
			row[j+1] = y / r1[j+1]
			z -= row[j+1] * r2[j+1]
			w -= row[j+1] * r3[j+1]
			row[j+2] = z / r2[j+2]
			w -= row[j+2] * r3[j+2]
			row[j+3] = w / r3[j+3]
		}
		for ; j <= i; j++ {
			sum := a[i*d+j]
			for kk := range j {
				sum -= l[i][kk] * l[j][kk]
			}
			if i == j {
				if sum <= 0 {
					return 0, fmt.Errorf("pivot %g non-positive at %d", sum, i)
				}
				l[i][i] = math.Sqrt(sum)
				half += math.Log(l[i][i])
			} else {
				//perfscan:ignore PS3016 Cholesky kernel, small d, serial dependency; per-component parallel
				l[i][j] = sum / l[j][j]
			}
		}
	}
	return half, nil
}

// A nil dst requests only the log likelihood. In that case the temporary
// input doubles as exponential scratch and no normalized values are stored.
func gmmNormalize(dst, src []float64, needLog bool) float64 {
	if len(src) == 1 && math.Abs(src[0]) < math.Inf(1) {
		value := src[0]
		if dst != nil {
			dst[0] = 1
		}
		if needLog {
			return value
		}
		return 0
	}
	mx := math.Inf(-1)
	for _, v := range src {
		if v > mx {
			mx = v
		}
	}
	if math.IsInf(mx, -1) {
		for c := range dst {
			dst[c] = math.Exp(src[c] - mx)
		}
		return mx
	}
	if dst == nil {
		return mx + math.Log(gmmExpSum(src, src, mx))
	}
	sum := gmmExpSum(dst, src, mx)
	inv := 1 / sum
	for c := range dst {
		dst[c] *= inv
	}
	if needLog {
		return mx + math.Log(sum)
	}
	return 0
}

// gmmKMeansPP picks k initial centers by the deterministic (seeded) k-means++
// scheme (Arthur & Vassilvitskii 2007): the first center is a random point, and
// each subsequent center is chosen with probability proportional to its squared
// distance to the nearest center already chosen.
func gmmKMeansPP(x [][]float64, k int, seed int64) [][]float64 {
	n := len(x)
	rng := rand.New(rand.NewSource(seed))
	centers := make([][]float64, 0, k)
	first := rng.Intn(n)
	centers = append(centers, append([]float64(nil), x[first]...))
	dist2 := make([]float64, n)
	for i := range dist2 {
		dist2[i] = math.Inf(1)
	}
	for len(centers) < k {
		last := centers[len(centers)-1]
		var total float64
		i := 0
		for ; i+4 <= n; i += 4 {
			a, b, c, e := squaredDistances4(last, x[i], x[i+1], x[i+2], x[i+3])
			for j, dd := range [4]float64{a, b, c, e} {
				if dd < dist2[i+j] {
					dist2[i+j] = dd
				}
				total += dist2[i+j]
			}
		}
		for ; i < n; i++ {
			dd := squaredEuclidean(x[i], last)
			if dd < dist2[i] {
				dist2[i] = dd
			}
			total += dist2[i]
		}
		target := rng.Float64() * total
		var acc float64
		pick := n - 1
		for i := range n {
			acc += dist2[i]
			if acc >= target {
				pick = i
				break
			}
		}
		centers = append(centers, append([]float64(nil), x[pick]...))
	}
	return centers
}

// exp(-746) is below half the smallest positive float64. Widely
// separated mixtures often have only a few surviving components.
// Test the endpoints to avoid an extra scan on dense rows.
func gmmExpSum(dst, src []float64, mx float64) float64 {
	// A finite gap this large selects the ordered scalar fallback even
	// with experimental ARM64 SIMD. Other architectures can reduce in
	// a different order, so leave their dispatch unchanged.
	if runtime.GOARCH == "arm64" && len(src) >= 8 && (gmmUnderflows(src[0]-mx) || gmmUnderflows(src[len(src)-1]-mx)) {
		var sum float64
		for i, v := range src {
			delta := v - mx
			var e float64
			if !(delta < -746) {
				e = math.Exp(delta)
			}
			dst[i] = e
			sum += e
		}
		return sum
	}
	return simd.ExpSumF64(dst, src, mx)
}

func gmmUnderflows(x float64) bool { return x < -746 && !math.IsInf(x, -1) }
