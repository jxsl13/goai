package classic

import (
	"fmt"
	"math"
	"math/bits"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
)

// FitCSR estimates Gaussian class statistics from compressed sparse
// observations. Implicit zeros contribute to both the population and
// class variances. Combining their identical contributions can change
// rounding compared with Fit. Model storage is dense per class.
func (m *GaussianNB) FitCSR(x CSR, y []int) error {
	n, d := len(y), x.Cols
	if n == 0 || len(x.RowPtr) != n+1 || d < 1 {
		return fmt.Errorf("classic: GaussianNB invalid CSR dimensions")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	if len(x.Values)/n == d {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*d:][:d:d]
		}
		return m.Fit(rows, y)
	}
	classes, yi := encodeLabels(y)
	k := len(classes)
	if d > math.MaxInt/32/k {
		return fmt.Errorf("classic: GaussianNB parameter matrix too large")
	}
	// For sparse inputs with fewer than two entries per parameter,
	// track the classes observed in each column during the mean pass.
	// Reuse the mask storage for the exclusive-feature index.
	var owners []int
	if k >= 4 && k <= bits.UintSize && d >= 96 && d <= 1<<20 && len(x.Values)/k < d*2 {
		owners = make([]int, d)
	}
	counts := make([]int, k)
	params := nbMatrix(4*k, d)
	theta, sigma := params[:k:k], params[k:2*k:2*k]
	global := make([]float64, 2*d)
	mean, variance := global[:d], global[d:]
	// Reuse the future normalization and inverse-variance buffers for
	// entry counts. Each count is exact for any addressable CSR input.
	occurrences := params[2*k : 3*k : 3*k]
	totals := params[3*k]
	for i, c := range yi {
		counts[c]++
		for j := x.RowPtr[i]; j < x.RowPtr[i+1]; j++ {
			col, v := x.ColInd[j], x.Values[j]
			if v == 0 {
				continue
			}
			mean[col] += v
			theta[c][col] += v
			totals[col]++
			occurrences[c][col]++
			if owners != nil {
				owners[col] |= 1 << c
			}
		}
	}
	nbScaleMeans(mean, theta, counts, n, 0, d)
	for j, v := range mean {
		variance[j] = (float64(n) - totals[j]) * v * v
	}
	for c, row := range theta {
		for j, v := range row {
			sigma[c][j] = (float64(counts[c]) - occurrences[c][j]) * v * v
		}
	}
	for i, c := range yi {
		for j := x.RowPtr[i]; j < x.RowPtr[i+1]; j++ {
			col, v := x.ColInd[j], x.Values[j]
			if v == 0 {
				continue
			}
			diff, local := v-mean[col], v-theta[c][col]
			variance[col] += diff * diff
			sigma[c][col] += local * local
		}
	}
	return m.finishNB(classes, counts, theta, sigma, occurrences, params[3*k:], variance, n, owners)
}

// PredictCSR returns the most probable class for each compressed sparse
// row. Uncertain score comparisons use the original ordered reduction.
func (m *GaussianNB) PredictCSR(x CSR) ([]int, error) {
	labels, _, err := m.scoreCSR(x, true, false)
	return labels, err
}

// PredictProbaCSR returns normalized probabilities in [GaussianNB.Classes]
// order for compressed sparse queries.
func (m *GaussianNB) PredictProbaCSR(x CSR) ([][]float64, error) {
	_, rows, err := m.scoreCSR(x, false, true)
	return rows, err
}

// JointLogLikelihoodCSR returns unnormalized class scores in the same
// feature order as [GaussianNB.JointLogLikelihood].
func (m *GaussianNB) JointLogLikelihoodCSR(x CSR) ([][]float64, error) {
	_, rows, err := m.scoreCSR(x, false, false)
	return rows, err
}

func (m *GaussianNB) scoreCSR(x CSR, labelsOnly, normalize bool) ([]int, [][]float64, error) {
	if !m.fitted || x.Cols != m.nFeat {
		return nil, nil, fmt.Errorf("classic: GaussianNB needs a fitted model and matching CSR width")
	}
	if _, err := x.validate(); err != nil {
		return nil, nil, err
	}
	n, k := len(x.RowPtr)-1, len(m.classes)
	if n > 0 && len(x.Values)/n == m.nFeat {
		dense := make([][]float64, n)
		for i := range dense {
			dense[i] = x.Values[i*m.nFeat:][:m.nFeat:m.nFeat]
		}
		if labelsOnly {
			labels, err := m.Predict(dense)
			return labels, nil, err
		}
		return nil, m.scoreRows(dense, normalize), nil
	}
	var labels []int
	var data []float64
	var rows [][]float64
	if labelsOnly {
		labels = make([]int, n)
	} else {
		if n > math.MaxInt/8/k {
			return nil, nil, fmt.Errorf("classic: GaussianNB output too large")
		}
		rows = make([][]float64, n)
		data = make([]float64, n*k)
		for i := range rows {
			rows[i] = data[i*k:][:k:k]
		}
	}
	// If most rows need exact scores, gather a bounded tile at a
	// time and use the same vectorized reductions as dense batches.
	if !labelsOnly && n >= 16 && m.nFeat >= 8 && m.nFeat <= 4096 {
		replay := !normalize || m.zero == nil
		if !replay {
			uncertain := 0
			for i := range 8 {
				q := x.row(i * n / 8)
				if nbSparseWinner(m, q.cols, q.vals, true) < 0 {
					uncertain++
				}
			}
			replay = uncertain >= 4
		}
		if replay {
			m.csrTiles(x, data, normalize)
			return nil, rows, nil
		}
	}
	work := func(lo, hi int) {
		var dense []float64
		var replay nbReplay
		var buf *nbBuffer
		for i := lo; i < hi; i++ {
			q := x.row(i)
			partial := false
			if (labelsOnly || normalize) && m.zero != nil && len(q.cols) <= m.nFeat/4 {
				var scratch []float64
				if normalize && m.nFeat > nbWideFeatures {
					scratch = rows[i]
				}
				var c int
				c, partial = nbSparseDecision(m, q.cols, q.vals, normalize, scratch)
				if c >= 0 {
					if labelsOnly {
						labels[i] = m.classes[c]
					} else {
						clear(scratch)
						rows[i][c] = 1
					}
					continue
				}
			}
			if normalize && n >= 16 && m.zero != nil && k >= 8 && k <= 512 && m.nFeat <= nbWideFeatures {
				if buf == nil {
					buf = nbScratch(m.nFeat)
				}
				row := buf.packed[replay.count*m.nFeat:][:m.nFeat]
				clear(row)
				for j, c := range q.cols {
					row[c] = q.vals[j]
				}
				replay.add(m, row, rows[i])
				continue
			}
			if dense == nil {
				dense = make([]float64, m.nFeat)
			}
			for j, c := range q.cols {
				dense[c] = q.vals[j]
			}
			if labelsOnly {
				labels[i] = m.jointArgmax(dense)
			} else {
				if partial {
					m.replayContributors(dense, rows[i])
				} else {
					m.jointInto(dense, rows[i])
				}
				if normalize {
					nbNormalize(rows[i])
				}
			}
			for _, c := range q.cols {
				dense[c] = 0
			}
		}
		replay.finish(m)
		if buf != nil {
			buf.release()
		}
	}
	if n >= 32 && n*m.nFeat*k >= 1<<16 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows(n, work)
	} else {
		work(0, n)
	}
	return labels, rows, nil
}

func (m *GaussianNB) csrTiles(x CSR, out []float64, normalize bool) {
	n, k := len(x.RowPtr)-1, len(m.classes)
	work := func(lo, hi int) {
		var tile [16][]float64
		var data []float64
		if m.nFeat <= nbWideFeatures {
			// The same pool also serves packed scores. Clear its active
			// prefix once before scattering the first sparse tile.
			buf := nbScratch(m.nFeat)
			defer buf.release()
			data = buf.packed[:16*m.nFeat]
			clear(data)
		} else {
			data = make([]float64, 16*m.nFeat)
		}
		for i := range tile {
			tile[i] = data[i*m.nFeat:][:m.nFeat:m.nFeat]
		}
		step := 4
		if !nbVectorFit || m.nFeat <= nbWideFeatures {
			step = 16
		}
		for i := lo; i < hi; i += 16 {
			count := min(16, hi-i)
			for j, row := range tile[:count] {
				q := x.row(i + j)
				for a, c := range q.cols {
					row[c] = q.vals[a]
				}
			}
			m.scoreRange(tile[:count], out[i*k:][:count*k], nil, normalize, step, 0, (count+step-1)/step, nil)
			for j, row := range tile[:count] {
				for _, c := range x.row(i + j).cols {
					row[c] = 0
				}
			}
		}
	}
	if n*m.nFeat*k >= 1<<16 && runtime.GOMAXPROCS(0) > 1 {
		parallel.Rows((n+15)/16, func(lo, hi int) { work(lo*16, min(hi*16, n)) })
	} else {
		work(0, n)
	}
}

// Recompute every possible contributor in feature order. Classes
// marked -Inf already have an exactly zero normalized probability.
func (m *GaussianNB) replayContributors(row, out []float64) {
	for c, v := range out {
		if math.IsInf(v, -1) {
			continue
		}
		score := m.logPrior[c]
		theta, logs, weights := m.theta[c], m.logNorm[c], m.invSigma[c]
		for j, x := range row {
			delta := x - theta[j]
			score += logs[j] - .5*delta*delta*weights[j]
		}
		out[c] = score
	}
}
