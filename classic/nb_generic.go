//go:build !arm64 || purego || race

package classic

import "math"

const nbVectorFit = false

func nbMeans(_ [][]float64, _ []int, _ [][]float64, _ []float64, lo, _ int) int           { return lo }
func nbVariances(_ [][]float64, _ []int, _, _ [][]float64, _, _ []float64, lo, _ int) int { return lo }

func nbScore4(x [][]float64, theta, norm, inv []float64, prior float64) [4]float64 {
	return nbScalar4(x, theta, norm, inv, prior)
}

// Share each parameter load across eight queries. Keep a separate
// accumulator per query so additions stay in feature order.
func (m *GaussianNB) scoreTiles(x [][]float64, rows []float64, labels []int, first, stop int, _ []float64) int {
	i := first
	d, k := m.nFeat, len(m.classes)
	for ; i+8 <= stop; i += 8 {
		r0, r1, r2, r3 := x[i][:d], x[i+1][:d], x[i+2][:d], x[i+3][:d]
		r4, r5, r6, r7 := x[i+4][:d], x[i+5][:d], x[i+6][:d], x[i+7][:d]
		var high [8]float64
		if labels != nil {
			for j := range high {
				high[j] = math.Inf(-1)
				labels[i+j] = m.classes[0]
			}
		}
		for c, prior := range m.logPrior {
			theta, norm, inv := m.theta[c][:d], m.logNorm[c][:d], m.invSigma[c][:d]
			s0, s1, s2, s3, s4, s5, s6, s7 := prior, prior, prior, prior, prior, prior, prior, prior
			for j, mu := range theta {
				v, w := norm[j], inv[j]
				x0 := r0[j] - mu
				s0 += v - .5*x0*x0*w
				x1 := r1[j] - mu
				s1 += v - .5*x1*x1*w
				x2 := r2[j] - mu
				s2 += v - .5*x2*x2*w
				x3 := r3[j] - mu
				s3 += v - .5*x3*x3*w
				x4 := r4[j] - mu
				s4 += v - .5*x4*x4*w
				x5 := r5[j] - mu
				s5 += v - .5*x5*x5*w
				x6 := r6[j] - mu
				s6 += v - .5*x6*x6*w
				x7 := r7[j] - mu
				s7 += v - .5*x7*x7*w
			}
			scores := [8]float64{s0, s1, s2, s3, s4, s5, s6, s7}
			if labels == nil {
				for j, v := range scores {
					rows[(i+j)*k+c] = v
				}
			} else {
				for j, v := range scores {
					if v > high[j] {
						high[j] = v
						labels[i+j] = m.classes[c]
					}
				}
			}
		}
	}
	return i
}
