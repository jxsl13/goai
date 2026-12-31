//go:build !arm64 || purego

package classic

// Solve four queries with each factor row, reusing the coefficients
// and retaining the feature order of the single-query density.
func (m *GaussianMixture) evaluateBlocks(x [][]float64, lo, hi int, logW []float64, sc *gmmScratch, finish func(int, []float64)) int {
	d, k := m.nFeat, m.cfg.k
	if d < 4 || hi-lo < 4 {
		return lo
	}
	sc.tile = gmmFit(sc.tile, 4*k)
	const log2pi = 1.8378770664093453
	for ; lo+4 <= hi; lo += 4 {
		a, b, u, v := x[lo][:d], x[lo+1][:d], x[lo+2][:d], x[lo+3][:d]
		for c := range k {
			var q0, q1, q2, q3 float64
			mean := m.Means[c][:d]
			if m.cfg.covariance == GMMDiag {
				inv := m.invCov[c][:d]
				for j, mu := range mean {
					s0, s1, s2, s3 := a[j]-mu, b[j]-mu, u[j]-mu, v[j]-mu
					q0 += s0 * s0 * inv[j]
					q1 += s1 * s1 * inv[j]
					q2 += s2 * s2 * inv[j]
					q3 += s3 * s3 * inv[j]
				}
			} else {
				y0, y1, y2, y3 := sc.y4[0], sc.y4[1], sc.y4[2], sc.y4[3]
				for j, mu := range mean {
					s0, s1, s2, s3 := a[j]-mu, b[j]-mu, u[j]-mu, v[j]-mu
					for i, l := range m.chol[c][j][:j] {
						s0 -= l * y0[i]
						s1 -= l * y1[i]
						s2 -= l * y2[i]
						s3 -= l * y3[i]
					}
					scale := m.invCholDiag[c][j]
					y0[j], y1[j], y2[j], y3[j] = s0*scale, s1*scale, s2*scale, s3*scale
					q0 += y0[j] * y0[j]
					q1 += y1[j] * y1[j]
					q2 += y2[j] * y2[j]
					q3 += y3[j] * y3[j]
				}
			}
			for i, sq := range [4]float64{q0, q1, q2, q3} {
				density := -0.5*(float64(d)*log2pi+sq) - m.logDetHalf[c]
				sc.tile[i*k+c] = logW[c] + density
			}
		}
		for i := range 4 {
			finish(lo+i, sc.tile[i*k:][:k])
		}
	}
	return lo
}
