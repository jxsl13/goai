package classic

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// NBOption configures a [GaussianNB]. Options follow the functional-options
// idiom (§C12) and are prefixed WithNB* so they never collide with the other
// classic estimators' option namespaces.
type NBOption func(*nbConfig)

type nbConfig struct {
	varSmoothing float64
}

func defaultNBConfig() nbConfig {
	return nbConfig{varSmoothing: 1e-9}
}

// WithNBVarSmoothing sets the variance-smoothing fraction (default 1e-9,
// matching scikit-learn's var_smoothing). The largest per-feature variance in
// the whole training set, scaled by this fraction, is added to every class's
// per-feature variance. It stabilises the Gaussian likelihood and prevents a
// division by zero on a constant (zero-variance) feature. Negative values are
// clamped to 0.
func WithNBVarSmoothing(e float64) NBOption {
	return func(c *nbConfig) {
		if e < 0 {
			e = 0
		}
		c.varSmoothing = e
	}
}

// GaussianNB is a Gaussian Naive Bayes classifier (Hastie, Tibshirani &
// Friedman, "The Elements of Statistical Learning", 2nd ed. §6.6.3, and Bishop,
// "Pattern Recognition and Machine Learning" §4.2, §C18). It assumes the
// features are conditionally independent given the class and that each feature
// is Gaussian within a class. Fit estimates a per-class prior plus a per-class
// per-feature mean and variance; Predict returns the class maximising the
// log-posterior
//
//	log P(y) + Σᵢ log N(xᵢ; μ_{y,i}, σ²_{y,i}).
//
// Ties in the argmax break to the lowest class label (numpy.argmax over
// scikit-learn's sorted classes_), so predictions match scikit-learn's
// GaussianNB and the log-posterior is a closed form that agrees to ~1e-6.
//
// # For AI practitioners
//
// Construct with [NewGaussianNB] (optionally [WithNBVarSmoothing]), then
// [GaussianNB.Fit] then [GaussianNB.Predict] or [GaussianNB.PredictProba].
// Fit is a single pass over the data — there is no iterative optimisation — so
// it is an extremely cheap, well-calibrated baseline for tabular classification.
// [GaussianNB.JointLogLikelihood] exposes the unnormalised per-class
// log-posterior for inspection.
//
// # For everyone else
//
// Naive Bayes asks, for each candidate class, "how likely is this class overall,
// and how well does each measurement fit what I usually see for that class?" It
// multiplies those likelihoods together (naively assuming the measurements are
// independent) and picks the class with the highest total. It is fast and
// surprisingly hard to beat as a first attempt.
type GaussianNB struct {
	cfg      nbConfig
	classes  []int       // sorted distinct labels
	logPrior []float64   // log P(y) per class
	theta    [][]float64 // [nClasses][nFeat] means
	sigma    [][]float64 // [nClasses][nFeat] smoothed variances
	logNorm  [][]float64 // [nClasses][nFeat] cached −½·log(2πσ²) Gaussian log-norm consts
	invSigma [][]float64 // [nClasses][nFeat] cached 1/σ² so jointRow multiplies instead of dividing
	epsilon  float64     // absolute variance-smoothing amount added
	nFeat    int
	fitted   bool
	halfSafe bool
	zero     []nbZero

	exclusive []int
	zeroBound float64
}

// NewGaussianNB constructs an unfitted Gaussian Naive Bayes classifier. The
// default variance smoothing (1e-9) matches scikit-learn.
func NewGaussianNB(opts ...NBOption) *GaussianNB {
	cfg := defaultNBConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &GaussianNB{cfg: cfg}
}

// Fit estimates the per-class priors, means and variances from X[n][d] and
// integer labels y[n]. The sorted distinct labels define the classes. It errors
// on empty, ragged or mismatched input.
func (m *GaussianNB) Fit(x [][]float64, y []int) error {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return err
	}
	classes, yi := encodeLabels(y)
	nc := len(classes)
	n := len(x)

	// Compute global and per-class statistics together. Each feature still
	// sees samples in input order, including both variance reductions.
	counts := make([]int, nc)
	// The native statistics kernels use a contiguous class stride of d.
	params := nbMatrix(4*nc, d)
	theta, sigma := params[:nc:nc], params[nc:2*nc:2*nc]
	logNorm, invSigma := params[2*nc:3*nc:3*nc], params[3*nc:]
	global := make([]float64, 2*d)
	mean, variance := global[:d], global[d:]
	// Keep the fused count and mean pass on serial portable builds.
	if d < 4 || !nbVectorFit && (d < 192 || n*d < 1<<18 || runtime.GOMAXPROCS(0) == 1 || parallel.Workers() == 1) {
		for i, row := range x {
			c := yi[i]
			counts[c]++
			tc := theta[c][:d]
			for j, v := range row[:d] {
				mean[j] += v
				tc[j] += v
			}
		}
		nbScaleMeans(mean, theta, counts, n, 0, d)
		for i, row := range x {
			c := yi[i]
			tc, sc := theta[c][:d], sigma[c][:d]
			for j, v := range row[:d] {
				dv, dc := v-mean[j], v-tc[j]
				variance[j] += dv * dv
				sc[j] += dc * dc
			}
		}
	} else {
		for _, c := range yi {
			counts[c]++
		}
		if n*d >= 1<<18 && d >= 192 {
			parallel.Rows((d+63)/64, func(lo, hi int) {
				nbFitBand(x, yi, counts, theta, sigma, mean, variance, lo*64, min(hi*64, d))
			})
		} else {
			nbFitBand(x, yi, counts, theta, sigma, mean, variance, 0, d)
		}
	}
	return m.finishNB(classes, counts, theta, sigma, logNorm, invSigma, variance, n, nil)
}

func (m *GaussianNB) finishNB(classes, counts []int, theta, sigma, logNorm, invSigma [][]float64, variance []float64, n int, owners []int) error {
	d, nc := len(variance), len(classes)
	maxVar := 0.0
	for _, sum := range variance {
		if v := sum / float64(n); v > maxVar {
			maxVar = v
		}
	}
	// Var-smoothing (§V3) prevents ÷0 by adding epsilon = varSmoothing·maxVar to every
	// class-feature variance — but epsilon collapses to 0 when maxVar is 0 (every
	// feature constant across the whole dataset), so the Gaussian would divide by zero
	// and PredictProba would return NaN with no error. A zero-variance dataset carries
	// no signal for a Gaussian model; reject it loudly instead.
	if maxVar == 0 {
		return fmt.Errorf("classic: GaussianNB every feature has zero variance (constant data); cannot fit")
	}
	epsilon := m.cfg.varSmoothing * maxVar

	logPrior := make([]float64, nc)
	for c := range nc {
		count := float64(counts[c])
		logPrior[c] = math.Log(count / float64(n))
		row, logs, weights := sigma[c], logNorm[c], invSigma[c]
		for j, v := range row {
			smoothed := v/count + epsilon
			row[j] = smoothed
			logs[j] = -0.5 * math.Log(2*math.Pi*smoothed)
			weights[j] = 1 / smoothed
		}
	}

	// Checking each query tile pays off only across many classes.
	m.halfSafe = nbVectorFit && nc >= 24 && nc <= 512 && d >= 8 && d <= nbWideFeatures
	if m.halfSafe {
		for c := range nc {
			if !nbHalfSafeValues(theta[c]) || !nbHalfSafeValues(invSigma[c]) {
				m.halfSafe = false
				break
			}
		}
	}
	m.classes = classes
	m.theta = theta
	m.sigma = sigma
	m.logNorm = logNorm
	m.invSigma = invSigma
	m.logPrior = logPrior
	m.epsilon = epsilon
	m.nFeat = d
	m.prepareZeros(owners)
	m.fitted = true
	return nil
}

// jointRow returns the unnormalised log-posterior log P(y)+Σ log N(xᵢ;μ,σ²) for
// each class on one query row.
func (m *GaussianNB) jointRow(row []float64) []float64 {
	out := make([]float64, len(m.classes))
	m.jointInto(row, out)
	return out
}

func (m *GaussianNB) jointInto(row, out []float64) {
	nc := len(m.classes)
	// Unroll-and-jam the class loop by 2: each row[j] load feeds two independent
	// per-class accumulators, while each class keeps its own contiguous theta/
	// logNorm/invSigma row (locality preserved). Each ll_c still sums j ascending
	// with the same ln[j]-0.5·dv²·iv[j] terms -> bit-identical.
	c := 0
	//perfscan:ignore PS3066 Predict width-check/argmax; jointRow-dominated
	for ; c+1 < nc; c += 2 {
		ll0, ll1 := m.logPrior[c], m.logPrior[c+1]
		ln0, iv0, th0 := m.logNorm[c], m.invSigma[c], m.theta[c]
		ln1, iv1, th1 := m.logNorm[c+1], m.invSigma[c+1], m.theta[c+1]
		//perfscan:ignore PS3010 Predict argmax over nc classes; low trip-count
		for j := 0; j < m.nFeat; j++ {
			rj := row[j]
			d0 := rj - th0[j]
			ll0 += ln0[j] - 0.5*d0*d0*iv0[j]
			d1 := rj - th1[j]
			ll1 += ln1[j] - 0.5*d1*d1*iv1[j]
		}
		out[c], out[c+1] = ll0, ll1
	}
	for ; c < nc; c++ {
		ll := m.logPrior[c]
		ln, iv, th := m.logNorm[c], m.invSigma[c], m.theta[c]
		//perfscan:ignore PS3010 PredictProba range over rows; jointRow-dominated
		for j := 0; j < m.nFeat; j++ {
			dv := row[j] - th[j]
			ll += ln[j] - 0.5*dv*dv*iv[j]
		}
		out[c] = ll
	}
}

// jointArgmax handles a single query without allocating a score vector.
func (m *GaussianNB) jointArgmax(row []float64) int {
	nc := len(m.classes)
	best, bestLL := 0, math.Inf(-1)
	c := 0
	//perfscan:ignore PS3066 PredictProba softmax max-loop over nc; cheap
	for ; c+1 < nc; c += 2 {
		ll0, ll1 := m.logPrior[c], m.logPrior[c+1]
		ln0, iv0, th0 := m.logNorm[c], m.invSigma[c], m.theta[c]
		ln1, iv1, th1 := m.logNorm[c+1], m.invSigma[c+1], m.theta[c+1]
		ln0, iv0, th0 = ln0[:len(row)], iv0[:len(row)], th0[:len(row)]
		ln1, iv1, th1 = ln1[:len(row)], iv1[:len(row)], th1[:len(row)]
		//perfscan:ignore PS3010 PredictProba exp loop over nc classes; small
		for j, rj := range row {
			d0 := rj - th0[j]
			ll0 += ln0[j] - 0.5*d0*d0*iv0[j]
			d1 := rj - th1[j]
			ll1 += ln1[j] - 0.5*d1*d1*iv1[j]
		}
		if ll0 > bestLL { // class c first (ascending), strict ⇒ lowest label wins ties
			bestLL, best = ll0, c
		}
		if ll1 > bestLL {
			bestLL, best = ll1, c+1
		}
	}
	for ; c < nc; c++ {
		ll := m.logPrior[c]
		ln, iv, th := m.logNorm[c], m.invSigma[c], m.theta[c]
		//perfscan:ignore PS3010 Theta accessor copy; not a hot path
		for j := 0; j < m.nFeat; j++ {
			dv := row[j] - th[j]
			ll += ln[j] - 0.5*dv*dv*iv[j]
		}
		if ll > bestLL {
			bestLL, best = ll, c
		}
	}
	return m.classes[best]
}

// JointLogLikelihood returns, for each row of X, the unnormalised per-class
// log-posterior log P(y)+Σᵢ log N(xᵢ;μ,σ²) (scikit-learn's
// _joint_log_likelihood). Column j corresponds to [GaussianNB.Classes]()[j]. It
// errors if called before Fit or on a width mismatch.
func (m *GaussianNB) JointLogLikelihood(x [][]float64) ([][]float64, error) {
	if err := m.validateNB(x, "JointLogLikelihood"); err != nil {
		return nil, err
	}
	return m.scoreRows(x, false), nil
}

// Predict returns the predicted label (argmax log-posterior, ties to the lowest
// label) for each row of X. It errors if called before Fit or on a width
// mismatch.
func (m *GaussianNB) Predict(x [][]float64) ([]int, error) {
	if err := m.validateNB(x, "Predict"); err != nil {
		return nil, err
	}
	if len(x) == 1 {
		return []int{m.jointArgmax(x[0])}, nil
	}
	out := make([]int, len(x))
	m.predictLabels(x, out)
	return out, nil
}

// PredictProba returns the normalised posterior distribution P(y|x) over classes
// for each row of X, computed from the joint log-likelihood by a numerically
// stable softmax (subtracting the row max before exponentiating). Column j
// corresponds to [GaussianNB.Classes]()[j]. It errors if called before Fit or on
// a width mismatch.
func (m *GaussianNB) PredictProba(x [][]float64) ([][]float64, error) {
	if err := m.validateNB(x, "PredictProba"); err != nil {
		return nil, err
	}
	return m.scoreRows(x, true), nil
}

// JointLogLikelihoodInto writes the same scores as JointLogLikelihood to
// dst in row-major order. Its length must equal len(x) times the number of
// classes. The destination must not overlap the input observations.
// Validation errors leave dst unchanged.
func (m *GaussianNB) JointLogLikelihoodInto(dst []float64, x [][]float64) error {
	return m.predictScoresInto(dst, x, false, "JointLogLikelihoodInto")
}

// PredictProbaInto writes the same probabilities as PredictProba to dst
// in row-major order, with columns in Classes order. Its length must equal
// len(x) times the number of classes. The destination must not overlap
// the input observations. Validation errors leave dst unchanged.
func (m *GaussianNB) PredictProbaInto(dst []float64, x [][]float64) error {
	return m.predictScoresInto(dst, x, true, "PredictProbaInto")
}

// PredictInto writes one predicted class label per observation to dst.
// Its length must equal len(x). Validation errors leave dst unchanged.
func (m *GaussianNB) PredictInto(dst []int, x [][]float64) error {
	if err := m.validateNB(x, "PredictInto"); err != nil {
		return err
	}
	if len(dst) != len(x) {
		return fmt.Errorf("classic: GaussianNB.PredictInto destination length %d, want %d", len(dst), len(x))
	}
	m.predictLabels(x, dst)
	return nil
}

func (m *GaussianNB) validateNB(x [][]float64, op string) error {
	// Keep the common single-observation check small enough to inline.
	if m.fitted && len(x) == 1 && len(x[0]) == m.nFeat {
		return nil
	}
	return m.checkNBRows(x, op)
}

func (m *GaussianNB) checkNBRows(x [][]float64, op string) error {
	if !m.fitted {
		return fmt.Errorf("classic: GaussianNB.%s before Fit", op)
	}
	for i, row := range x {
		if len(row) != m.nFeat {
			return fmt.Errorf("classic: row %d width %d, want %d", i, len(row), m.nFeat)
		}
	}
	return nil
}

func (m *GaussianNB) predictScoresInto(dst []float64, x [][]float64, normalize bool, op string) error {
	if err := m.validateNB(x, op); err != nil {
		return err
	}
	k := len(m.classes)
	if len(dst)/k != len(x) || len(dst)%k != 0 {
		return fmt.Errorf("classic: GaussianNB.%s destination length %d, want %d rows of %d", op, len(dst), len(x), k)
	}
	m.fillScores(x, dst, normalize)
	return nil
}

func (m *GaussianNB) predictLabels(x [][]float64, out []int) {
	if len(x) < 4 {
		for i, row := range x {
			out[i] = m.jointArgmax(row)
		}
	} else {
		m.scoreBatch(x, nil, out, false)
	}
}

// Classes returns a copy of the sorted distinct labels seen during Fit; column j
// of [GaussianNB.PredictProba] / [GaussianNB.JointLogLikelihood] corresponds to
// Classes()[j].
func (m *GaussianNB) Classes() []int { return append([]int(nil), m.classes...) }

// Theta returns a copy of the fitted per-class per-feature means (scikit-learn's
// theta_), shape [nClasses][nFeatures], rows aligned with [GaussianNB.Classes].
func (m *GaussianNB) Theta() [][]float64 { return copyMatrix(m.theta) }

// Sigma returns a copy of the fitted per-class per-feature variances including
// the added smoothing (scikit-learn's var_), shape [nClasses][nFeatures].
func (m *GaussianNB) Sigma() [][]float64 { return copyMatrix(m.sigma) }

// Epsilon returns the absolute variance-smoothing amount added to every variance
// (scikit-learn's epsilon_ = var_smoothing · max feature variance).
func (m *GaussianNB) Epsilon() float64 { return m.epsilon }

// copyMatrix returns a deep copy of a [][]float64.
func copyMatrix(a [][]float64) [][]float64 {
	out := make([][]float64, len(a))
	for i, r := range a {
		out[i] = append([]float64(nil), r...)
	}
	return out
}

func nbScaleMeans(mean []float64, theta [][]float64, counts []int, n, lo, hi int) {
	for j := lo; j < hi; j++ {
		mean[j] /= float64(n)
	}
	for c, row := range theta {
		tc := row[lo:hi]
		for j := range tc {
			tc[j] /= float64(counts[c])
		}
	}
}

// Workers own disjoint features. Each reduction visits samples in input
// order, and class counts are already available to all workers.
func nbFitBand(x [][]float64, yi, counts []int, theta, sigma [][]float64, mean, variance []float64, lo, hi int) {
	first := nbMeans(x, yi, theta, mean, lo, hi)
	if first < hi {
		for i, row := range x {
			tc := theta[yi[i]]
			for j := first; j < hi; j++ {
				mean[j] += row[j]
				tc[j] += row[j]
			}
		}
	}
	nbScaleMeans(mean, theta, counts, len(x), lo, hi)
	first = nbVariances(x, yi, theta, sigma, mean, variance, lo, hi)
	if first < hi {
		for i, row := range x {
			c := yi[i]
			tc, sc := theta[c], sigma[c]
			for j := first; j < hi; j++ {
				dv, dc := row[j]-mean[j], row[j]-tc[j]
				variance[j] += dv * dv
				sc[j] += dc * dc
			}
		}
	}
}

// For accepted inputs a nonzero difference between a feature and its
// mean has magnitude in [2^-503, 2^511]. Both its square and half its
// square are normal. Halving an accepted inverse variance is exact too,
// so the ARM64 kernel can move the factor of 1/2 onto the shared weight
// without changing either rounding step. Reject nonfinite values.
// The unsigned subtraction also rejects magnitudes below the lower bound.
func nbHalfSafeValues(a []float64) bool {
	lo, hi := math.Float64bits(0x1p-450), math.Float64bits(0x1p510)
	for _, v := range a {
		if math.Float64bits(math.Abs(v))-lo > hi-lo && v != 0 {
			return false
		}
	}
	return true
}
