package classic

import (
	"math"
	"runtime"
	"sync/atomic"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// Each row owns its capacity so appending cannot overwrite another row.
func nbMatrix(n, k int) [][]float64 {
	rows := make([][]float64, n)
	data := make([]float64, n*k)
	for i := range rows {
		rows[i] = data[i*k : (i+1)*k : (i+1)*k]
	}
	return rows
}

func (m *GaussianNB) scoreRows(x [][]float64, normalize bool) [][]float64 {
	if len(x) == 1 {
		row := m.jointRow(x[0])
		if normalize {
			nbNormalize(row)
		}
		return [][]float64{row}
	}
	k := len(m.classes)
	data := make([]float64, len(x)*k)
	m.fillScores(x, data, normalize)
	rows := make([][]float64, len(x))
	for i := range rows {
		rows[i] = data[i*k:][:k:k]
	}
	return rows
}

func (m *GaussianNB) fillScores(x [][]float64, data []float64, normalize bool) {
	if len(x) < 4 {
		k := len(m.classes)
		for i, row := range x {
			dst := data[i*k:][:k]
			m.jointInto(row, dst)
			if normalize {
				nbNormalize(dst)
			}
		}
	} else {
		m.scoreBatch(x, data, nil, normalize)
	}
}

const nbTileFeatures = 128
const nbWideFeatures = 1024

// A batch either streams the winning label or stores the scores in
// the returned rows. Visit classes in order so ties use the lowest label.
func (m *GaussianNB) scoreBatch(x [][]float64, rows []float64, labels []int, normalize bool) {
	if m.sparseBatch(x, rows, labels, normalize) {
		return
	}
	if m.nFeat*len(m.classes) >= 128 && len(m.classes) >= 4 {
		if b := compactQueries(x); b != nil {
			x = b.rows
			if labels != nil {
				defer expandPredictions(b, labels)
			} else {
				defer expandColumns(b, rows, len(m.classes))
			}
		}
	}
	n := len(x)
	// A 16-row tile amortizes packing over classes. For wide rows with
	// few classes the four-row kernel is cheaper when writing all scores.
	d, k := m.nFeat, len(m.classes)
	terms := n * d * k
	// For small batches with two output columns, parallel packing and chunk claims cost
	// more than they save. Keep static groups for that score layout.
	staticPair := nbVectorFit && k == 2 && rows != nil && terms < 1<<17 &&
		parallel.Workers() > 1 && runtime.GOMAXPROCS(0) > 1
	step := 4
	if nbVectorFit && !staticPair && n >= 16 && d >= 8 && d <= nbWideFeatures && k >= 2 && k <= 512 &&
		(labels != nil || d <= 64 || k >= 8) {
		step = 16
	}
	if !nbVectorFit && n >= 8 && d >= 8 && k >= 2 {
		step = 8
	}
	groups := (n + step - 1) / step
	if terms < 1<<15 || groups == 1 || parallel.Workers() == 1 || runtime.GOMAXPROCS(0) == 1 {
		m.scoreRange(x, rows, labels, normalize, step, 0, groups, nil)
		return
	}
	// Let faster workers pick up more chunks. Claim whole row groups so
	// task order never changes the summation order for a prediction.
	// Limit dispatch overhead for smaller batches. Allow another worker
	// per 32K terms, then split the work into roughly six chunks per worker.
	workers := min(groups, parallel.Workers(), runtime.GOMAXPROCS(0), max(4, terms>>15))
	if !staticPair && groups >= 32 && terms >= 1<<16 && workers > 1 {
		var next atomic.Int64
		chunk := max(1, groups/(6*workers))
		parallel.Rows(workers, func(_, _ int) {
			var scratch []float64
			if nbVectorFit && step == 16 {
				p := nbScratch(d)
				defer p.release()
				scratch = p.packed
			}
			for {
				lo := int(next.Add(int64(chunk))) - chunk
				if lo >= groups {
					return
				}
				m.scoreRange(x, rows, labels, normalize, step, lo, min(groups, lo+chunk), scratch)
			}
		})
	} else {
		parallel.Rows(groups, func(lo, hi int) { m.scoreRange(x, rows, labels, normalize, step, lo, hi, nil) })
	}
}

func (m *GaussianNB) scoreRange(x [][]float64, rows []float64, labels []int, normalize bool, step, lo, hi int, scratch []float64) {
	n, k := len(x), len(m.classes)
	first, stop := lo*step, min(n, hi*step)
	i := first
	if step >= 8 {
		i = m.scoreTiles(x, rows, labels, first, stop, scratch)
	}
	for ; i+4 <= stop; i += 4 {
		var best [4]int
		var high [4]float64
		if labels != nil {
			for j := range high {
				high[j] = math.Inf(-1)
			}
		}
		for c := range m.classes {
			scores := nbScore4(x[i:i+4], m.theta[c], m.logNorm[c], m.invSigma[c], m.logPrior[c])
			if labels != nil {
				for j, v := range scores {
					if v > high[j] {
						best[j], high[j] = c, v
					}
				}
			} else {
				for j, v := range scores {
					rows[(i+j)*k+c] = v
				}
			}
		}
		if labels != nil {
			for j, c := range best {
				labels[i+j] = m.classes[c]
			}
		}
	}
	for ; i < stop; i++ {
		if labels != nil {
			labels[i] = m.jointArgmax(x[i])
		} else {
			m.jointInto(x[i], rows[i*k:][:k])
		}
	}
	if normalize {
		for i := first; i < stop; i++ {
			nbNormalize(rows[i*k:][:k])
		}
	}
}

func nbNormalize(row []float64) {
	high := math.Inf(-1)
	for _, v := range row {
		if v > high {
			high = v
		}
	}
	sum := simd.ExpSumF64Exact(row, row, high)
	for i := range row {
		row[i] /= sum
	}
}

func nbScalar4(x [][]float64, theta, norm, inv []float64, prior float64) [4]float64 {
	n := len(theta)
	a, b, c, d := x[0][:n], x[1][:n], x[2][:n], x[3][:n]
	norm, inv = norm[:n], inv[:n]
	s0, s1, s2, s3 := prior, prior, prior, prior
	for j, mu := range theta {
		l, w := norm[j], inv[j]
		x0, x1, x2, x3 := a[j]-mu, b[j]-mu, c[j]-mu, d[j]-mu
		s0 += l - .5*x0*x0*w
		s1 += l - .5*x1*x1*w
		s2 += l - .5*x2*x2*w
		s3 += l - .5*x3*x3*w
	}
	return [4]float64{s0, s1, s2, s3}
}
