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
				q0, q1, q2, q3 = m.fullQuad4(c, a, b, u, v, sc)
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

// fullQuad4 solves one component for four independent observations.
func (m *GaussianMixture) fullQuad4(c int, a, b, u, v []float64, sc *gmmScratch) (q0, q1, q2, q3 float64) {
	d := m.nFeat
	mean := m.Means[c][:d]
	y0, y1, y2, y3 := sc.y4[0], sc.y4[1], sc.y4[2], sc.y4[3]
	// Group four factor rows. The common prefix has sixteen
	// independent accumulators. Solve the remaining triangular
	// corner in order before moving to the next group.
	j := 0
	for ; j+4 <= d; j += 4 {
		l0 := m.chol[c][j][:j]
		mu0 := mean[j]
		s00, s01, s02, s03 := a[j]-mu0, b[j]-mu0, u[j]-mu0, v[j]-mu0
		l1 := m.chol[c][j+1][:j+1]
		mu1 := mean[j+1]
		s10, s11, s12, s13 := a[j+1]-mu1, b[j+1]-mu1, u[j+1]-mu1, v[j+1]-mu1
		l2 := m.chol[c][j+2][:j+2]
		mu2 := mean[j+2]
		s20, s21, s22, s23 := a[j+2]-mu2, b[j+2]-mu2, u[j+2]-mu2, v[j+2]-mu2
		l3 := m.chol[c][j+3][:j+3]
		mu3 := mean[j+3]
		s30, s31, s32, s33 := a[j+3]-mu3, b[j+3]-mu3, u[j+3]-mu3, v[j+3]-mu3
		for i := range j {
			s00 -= l0[i] * y0[i]
			s10 -= l1[i] * y0[i]
			s20 -= l2[i] * y0[i]
			s30 -= l3[i] * y0[i]
			s01 -= l0[i] * y1[i]
			s11 -= l1[i] * y1[i]
			s21 -= l2[i] * y1[i]
			s31 -= l3[i] * y1[i]
			s02 -= l0[i] * y2[i]
			s12 -= l1[i] * y2[i]
			s22 -= l2[i] * y2[i]
			s32 -= l3[i] * y2[i]
			s03 -= l0[i] * y3[i]
			s13 -= l1[i] * y3[i]
			s23 -= l2[i] * y3[i]
			s33 -= l3[i] * y3[i]
		}
		scale0 := m.invCholDiag[c][j]
		y0[j] = s00 * scale0
		q0 += y0[j] * y0[j]
		s10 -= l1[j] * y0[j]
		s20 -= l2[j] * y0[j]
		s30 -= l3[j] * y0[j]
		y1[j] = s01 * scale0
		q1 += y1[j] * y1[j]
		s11 -= l1[j] * y1[j]
		s21 -= l2[j] * y1[j]
		s31 -= l3[j] * y1[j]
		y2[j] = s02 * scale0
		q2 += y2[j] * y2[j]
		s12 -= l1[j] * y2[j]
		s22 -= l2[j] * y2[j]
		s32 -= l3[j] * y2[j]
		y3[j] = s03 * scale0
		q3 += y3[j] * y3[j]
		s13 -= l1[j] * y3[j]
		s23 -= l2[j] * y3[j]
		s33 -= l3[j] * y3[j]
		scale1 := m.invCholDiag[c][j+1]
		y0[j+1] = s10 * scale1
		q0 += y0[j+1] * y0[j+1]
		s20 -= l2[j+1] * y0[j+1]
		s30 -= l3[j+1] * y0[j+1]
		y1[j+1] = s11 * scale1
		q1 += y1[j+1] * y1[j+1]
		s21 -= l2[j+1] * y1[j+1]
		s31 -= l3[j+1] * y1[j+1]
		y2[j+1] = s12 * scale1
		q2 += y2[j+1] * y2[j+1]
		s22 -= l2[j+1] * y2[j+1]
		s32 -= l3[j+1] * y2[j+1]
		y3[j+1] = s13 * scale1
		q3 += y3[j+1] * y3[j+1]
		s23 -= l2[j+1] * y3[j+1]
		s33 -= l3[j+1] * y3[j+1]
		scale2 := m.invCholDiag[c][j+2]
		y0[j+2] = s20 * scale2
		q0 += y0[j+2] * y0[j+2]
		s30 -= l3[j+2] * y0[j+2]
		y1[j+2] = s21 * scale2
		q1 += y1[j+2] * y1[j+2]
		s31 -= l3[j+2] * y1[j+2]
		y2[j+2] = s22 * scale2
		q2 += y2[j+2] * y2[j+2]
		s32 -= l3[j+2] * y2[j+2]
		y3[j+2] = s23 * scale2
		q3 += y3[j+2] * y3[j+2]
		s33 -= l3[j+2] * y3[j+2]
		scale3 := m.invCholDiag[c][j+3]
		y0[j+3] = s30 * scale3
		q0 += y0[j+3] * y0[j+3]
		y1[j+3] = s31 * scale3
		q1 += y1[j+3] * y1[j+3]
		y2[j+3] = s32 * scale3
		q2 += y2[j+3] * y2[j+3]
		y3[j+3] = s33 * scale3
		q3 += y3[j+3] * y3[j+3]
	}
	for ; j < d; j++ {
		mu := mean[j]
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
	return q0, q1, q2, q3
}

func (m *GaussianMixture) csrPanel(_ int, _, _ []float64, _ float64) *gmmScratch { return nil }
func gmmPanelJoint(_, _ []float64, _ csrRow) bool                                { return false }
