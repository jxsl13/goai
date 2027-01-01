package classic

import (
	"errors"
	"fmt"
	"math"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

// LeaveOneOut returns, for every row, the prediction of a regression fitted to
// all the other rows. It does not change m.
//
// The result equals n separate calls of [LinearRegression.Fit] up to rounding, but
// one pass gives all of them: leaving row i out changes its residual e to e/(1−h),
// where h is the row's leverage (Cook & Weisberg 1982, §2.2).
//
// In plain terms: an honest error estimate that uses every row for testing once,
// for about the price of a few fits.
//
// Tall, well-conditioned designs can use a Cholesky solve. If the factor
// is poorly conditioned or a row has high leverage, the method uses
// centered Householder QR instead.
//
// It errors on collinear features, and when they become collinear without one of
// the rows.
func (m *LinearRegression) LeaveOneOut(x [][]float64, y []float64) ([]float64, error) {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return nil, err
	}
	n := len(x)
	if n < d+2 {
		return nil, fmt.Errorf("classic: LinearRegression.LeaveOneOut needs at least %d rows for %d features, got %d", d+2, d, n)
	}
	if n >= 128 && d >= 2 && d <= pressMax && n >= 8*d && n <= 65536 {
		if out := pressGram(x, y, d); out != nil {
			return out, nil
		}
	}
	return pressQR(x, y, d)
}

func pressQR(x [][]float64, y []float64, d int) ([]float64, error) {
	n := len(x)
	// Centering replaces the intercept, whose share of every leverage is 1/n.
	centered := tensor.New(tensor.F64, tensor.Shape{n, d})
	data := centered.Storage().F64()
	centerDesign(data, x, d)
	residual := append([]float64(nil), y...)
	for range 2 {
		var mean float64
		for _, v := range residual {
			mean += v
		}
		mean /= float64(n)
		for i := range residual {
			residual[i] -= mean
		}
	}
	basis, triangle, err := linalg.QR(centered)
	if err != nil {
		return nil, err
	}
	q, r := basis.Storage().F64(), triangle.Storage().F64()
	for j := range d {
		norm := 0.0
		for i := range j + 1 {
			norm = math.Hypot(norm, r[i*d+j])
		}
		if !(math.Abs(r[j*d+j]) > 1e-12*norm) {
			return nil, fmt.Errorf("classic: LinearRegression.LeaveOneOut feature %d is constant, collinear or not finite", j)
		}
	}
	// Project the target onto the columns, then take the fit away from every row.
	weights := make([]float64, d)
	for i, v := range residual {
		for j, e := range q[i*d:][:d] {
			weights[j] += e * v
		}
	}
	for i, e := range residual {
		leverage := 1 / float64(n)
		for j, v := range q[i*d:][:d] {
			e -= v * weights[j]
			leverage += v * v
		}
		rest := 1 - leverage
		if !(rest > 1e-12) {
			return nil, fmt.Errorf("classic: LinearRegression.LeaveOneOut features are collinear without row %d", i)
		}
		residual[i] = y[i] - e/rest
	}
	return residual, nil
}

// Accumulate the correction for the second centering pass while
// copying into QR storage. Preserve the order of both column sums.
func centerDesign(data []float64, x [][]float64, d int) {
	mean, correction := make([]float64, d), make([]float64, d)
	first := pcaSumPrefix(mean, x)
	for _, r := range x[first:] {
		for j, v := range r {
			mean[j] += v
		}
	}
	for j := range mean {
		mean[j] /= float64(len(x))
	}
	for i, r := range x {
		dst := data[i*d:][:d]
		for j, v := range r[:d] {
			u := v - mean[j]
			dst[j] = u
			correction[j] += u
		}
	}
	for j := range correction {
		correction[j] /= float64(len(x))
	}
	for i := range x {
		dst := data[i*d:][:d]
		for j, v := range correction {
			dst[j] -= v
		}
	}
}

// LeaveOneOut returns, for every row, the label predicted by a classifier fitted to
// all the other rows with the options of m. It does not change m.
//
// The result equals n separate calls of [GaussianNB.Fit] and [GaussianNB.Predict] up
// to rounding. Means and variances come from sums, so a row is taken out of its
// class's sums instead of adding up the other rows again.
//
// In plain terms: an honest accuracy estimate that uses every row for testing once,
// for about the price of a few fits.
func (m *GaussianNB) LeaveOneOut(x [][]float64, y []int) ([]int, error) {
	d, err := validateXY(x, len(x), len(y))
	if err != nil {
		return nil, err
	}
	if len(x) < 2 {
		return nil, errors.New("classic: GaussianNB.LeaveOneOut needs at least 2 rows")
	}
	s := newNBSums(x, y, d, m.cfg.varSmoothing)
	nc := len(s.classes)
	if p := s.prepareBounds(d); p != nil {
		defer p.release()
	}
	out := make([]int, len(x))
	// Keep the first error in input order even if workers finish out of order.
	var constant atomic.Int64
	constant.Store(int64(len(x)))
	band := func(lo, hi int) {
		scores, spread := make([]float64, nc), make([]float64, d)
		for i := lo; i < hi; i++ {
			best, ok := s.foldLabel(i, scores, spread)
			if !ok {
				for old := constant.Load(); int64(i) < old; old = constant.Load() {
					if constant.CompareAndSwap(old, int64(i)) {
						break
					}
				}
				return
			}
			out[i] = s.classes[best]
		}
	}
	if len(x)*nc*d < 1<<15 {
		band(0, len(x))
	} else {
		parallel.Rows(len(x), band)
	}
	if i := constant.Load(); i < int64(len(x)) {
		return nil, fmt.Errorf("classic: GaussianNB.LeaveOneOut every feature has zero variance without row %d", i)
	}
	return out, nil
}

// nbSums holds what every fold shares: the mean and the sum of squared deviations
// of each feature, per class and over all rows (the last group).
type nbSums struct {
	x                 [][]float64
	classes           []int
	label             []int
	count             []float64
	mean, dev         [][]float64
	smoothing         float64
	logCount, logLess []float64
	bounds            []nbFoldBound
	widestIndex       int
	otherBound        float64
}

func newNBSums(x [][]float64, y []int, d int, smoothing float64) *nbSums {
	classes, label := encodeLabels(y)
	all := len(classes)
	s := &nbSums{x: x, classes: classes, label: label, count: make([]float64, all+1),
		mean: nbMatrix(all+1, d), dev: nbMatrix(all+1, d), smoothing: smoothing}
	counts := make([]int, all)
	for _, c := range label {
		counts[c]++
	}
	logs := make([]float64, 2*all)
	s.logCount, s.logLess = logs[:all], logs[all:]
	for c, n := range counts {
		s.count[c] = float64(n)
		s.logCount[c] = math.Log(float64(n))
		s.logLess[c] = math.Log(float64(n - 1))
	}
	s.count[all] = float64(len(x))
	band := func(lo, hi int) {
		nbFitBand(x, label, counts, s.mean[:all], s.dev[:all], s.mean[all], s.dev[all], lo, hi)
	}
	if d >= 192 && len(x)*d >= 1<<18 {
		parallel.Rows((d+63)/64, func(lo, hi int) { band(64*lo, min(d, 64*hi)) })
	} else {
		band(0, d)
	}
	return s
}

// A row that holds almost all of a feature's spread leaves only rounding error
// behind when it is subtracted. Below this share the rest is added up again.
const nbRecompute = 1e-6

// Accumulate the largest remaining global spread or fill the
// held-out class's feature spreads. The recount handles cancellation.
func (s *nbSums) without(g, i int, spread []float64) float64 {
	row := s.x[i]
	n := s.count[g]
	dev, mean := s.dev[g][:len(row)], s.mean[g][:len(row)]
	var widest float64
	for j, v := range row {
		delta := v - mean[j]
		rest := dev[j] - delta*delta*n/(n-1)
		if !(rest > nbRecompute*dev[j] || dev[j] == 0) {
			rest = s.recount(g, j, i)
		}
		if spread == nil {
			widest = max(widest, rest)
		} else {
			spread[j] = rest
		}
	}
	return widest
}

func (s *nbSums) recount(g, j, i int) float64 {
	each := func(add func(v float64)) {
		for k, row := range s.x {
			if k != i && (g == len(s.classes) || s.label[k] == g) {
				add(row[j])
			}
		}
	}
	mean, dev := 0.0, 0.0
	each(func(v float64) { mean += v })
	mean /= s.count[g] - 1
	each(func(v float64) { dev += (v - mean) * (v - mean) })
	return dev
}

// scoreWithout fills scores with the joint log-likelihood of row i under the model
// of the other rows, up to a constant shared by all classes. It reports false when
// those rows are all alike. A class without other members scores −Inf.
func (s *nbSums) scoreWithout(i int, scores, spread []float64) bool {
	all := len(s.classes)
	widest := s.without(all, i, nil)
	if widest == 0 {
		return false
	}
	epsilon := s.smoothing * (widest / (s.count[all] - 1))
	for c := range scores {
		scores[c] = s.foldScore(i, c, epsilon, spread)
	}
	return true
}

func (s *nbSums) foldScore(i, c int, epsilon float64, spread []float64) float64 {
	row, own := s.x[i], s.label[i]
	prior := s.logCount[c]
	n, dev, shift := s.count[c], s.dev[c], 1.0
	if c == own {
		if n--; n == 0 {
			return math.Inf(-1)
		}
		s.without(c, i, spread)
		prior = s.logLess[c]
		// Without the row its class mean is n+1 over n times as far away.
		dev, shift = spread, (n+1)/n
	}
	mean, inv := s.mean[c][:len(row)], 1/n
	dev = dev[:len(row)]
	// The logarithm of the product replaces one logarithm per feature.
	product, logs, distance := 1.0, 0.0, 0.0
	for j, v := range row {
		variance := dev[j]*inv + epsilon
		delta := (v - mean[j]) * shift
		distance += delta * delta / variance
		if next := product * variance; next > 1e-100 && next < 1e100 {
			product = next
		} else {
			logs += math.Log(product) + math.Log(variance)
			product = 1
		}
	}
	return prior - 0.5*(logs+math.Log(product)+distance)
}
