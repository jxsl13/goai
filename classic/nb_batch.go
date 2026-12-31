package classic

import (
	"math"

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
	rows := nbMatrix(len(x), len(m.classes))
	if len(x) < 4 {
		for i, row := range x {
			m.jointInto(row, rows[i])
			if normalize {
				nbNormalize(rows[i])
			}
		}
	} else {
		m.scoreBatch(x, rows, nil, normalize)
	}
	return rows
}

// A batch either streams the winning label or stores the scores in
// the returned rows. Visit classes in order so ties use the lowest label.
func (m *GaussianNB) scoreBatch(x, rows [][]float64, labels []int, normalize bool) {
	n := len(x)
	work := func(lo, hi int) {
		first, stop := lo*4, min(n, hi*4)
		i := first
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
						rows[i+j][c] = v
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
				m.jointInto(x[i], rows[i])
			}
		}
		if normalize {
			for _, row := range rows[first:stop] {
				nbNormalize(row)
			}
		}
	}
	groups := (n + 3) / 4
	if n*m.nFeat*len(m.classes) >= 1<<15 && groups > 1 {
		parallel.Rows(groups, work)
	} else {
		work(0, groups)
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
	a, b, c, d := x[0], x[1], x[2], x[3]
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
