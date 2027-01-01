package classic

import (
	"errors"
	"fmt"
	"math"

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
	out := make([]int, len(x))
	constant := make([]bool, len(x))
	band := func(lo, hi int) {
		scores, spread := make([]float64, nc), make([]float64, d)
		for i := lo; i < hi; i++ {
			if !s.scoreWithout(i, scores, spread) {
				constant[i] = true
				return
			}
			best, bestScore := 0, math.Inf(-1)
			for c, v := range scores {
				if v > bestScore {
					best, bestScore = c, v
				}
			}
			out[i] = s.classes[best]
		}
	}
	if len(x)*nc*d < 1<<15 {
		band(0, len(x))
	} else {
		parallel.Rows(len(x), band)
	}
	for i, bad := range constant {
		if bad {
			return nil, fmt.Errorf("classic: GaussianNB.LeaveOneOut every feature has zero variance without row %d", i)
		}
	}
	return out, nil
}

// nbSums holds what every fold shares: the mean and the sum of squared deviations
// of each feature, per class and over all rows (the last group).
type nbSums struct {
	x         [][]float64
	classes   []int
	label     []int
	count     []float64
	mean, dev [][]float64
	smoothing float64
}

func newNBSums(x [][]float64, y []int, d int, smoothing float64) *nbSums {
	classes, label := encodeLabels(y)
	all := len(classes)
	s := &nbSums{x: x, classes: classes, label: label, count: make([]float64, all+1),
		mean: nbMatrix(all+1, d), dev: nbMatrix(all+1, d), smoothing: smoothing}
	for i, row := range x {
		own, total := s.mean[label[i]][:d], s.mean[all][:d]
		s.count[label[i]]++
		s.count[all]++
		for j, v := range row {
			own[j] += v
			total[j] += v
		}
	}
	for g, mean := range s.mean {
		for j := range mean {
			mean[j] /= s.count[g]
		}
	}
	for i, row := range x {
		own, total := s.mean[label[i]][:d], s.mean[all][:d]
		ownDev, totalDev := s.dev[label[i]][:d], s.dev[all][:d]
		for j, v := range row {
			a, b := v-own[j], v-total[j]
			ownDev[j] += a * a
			totalDev[j] += b * b
		}
	}
	return s
}

// A row that holds almost all of a feature's spread leaves only rounding error
// behind when it is subtracted. Below this share the rest is added up again.
const nbRecompute = 1e-6

// devWithout returns group g's sum of squared deviations of feature j without row i.
func (s *nbSums) devWithout(g, j, i int) float64 {
	dev, n := s.dev[g][j], s.count[g]
	delta := s.x[i][j] - s.mean[g][j]
	rest := dev - delta*delta*n/(n-1)
	if rest > nbRecompute*dev || dev == 0 {
		return rest
	}
	return s.recount(g, j, i)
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
	row, all, own := s.x[i], len(s.classes), s.label[i]
	widest := 0.0
	for j := range row {
		widest = max(widest, s.devWithout(all, j, i))
	}
	if widest == 0 {
		return false
	}
	epsilon := s.smoothing * (widest / (s.count[all] - 1))
	for c := range scores {
		n, dev, shift := s.count[c], s.dev[c], 1.0
		if c == own {
			if n--; n == 0 {
				scores[c] = math.Inf(-1)
				continue
			}
			for j := range row {
				spread[j] = s.devWithout(c, j, i)
			}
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
		scores[c] = math.Log(n) - 0.5*(logs+math.Log(product)+distance)
	}
	return true
}
