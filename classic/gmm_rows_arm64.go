//go:build !purego

package classic

// evaluateBlocks returns the first row left for the scalar tail.
func (m *GaussianMixture) evaluateBlocks(x [][]float64, lo, hi int, logW []float64, sc *gmmScratch, finish func(int, []float64)) int {
	if m.nFeat < 3 || hi-lo < 8 {
		return lo
	}
	k := m.cfg.k
	sc.tile = gmmFit(sc.tile, 8*(2*m.nFeat+k))
	for ; lo+8 <= hi; lo += 8 {
		values := m.logJoint8(x[lo:lo+8], logW, sc.tile)
		for r := range 8 {
			finish(lo+r, values[r*k:(r+1)*k])
		}
	}
	return lo
}

//go:noescape
func gmmQuad8(x, mean, inv, lower, solve, quad *float64, d int)

// Pack eight observations feature-major. In the triangular solve each
// coefficient can then serve all eight rows, in the same subtraction order
// as the scalar code. The returned joint scores are sample-major.
func (m *GaussianMixture) logJoint8(rows [][]float64, logW, work []float64) []float64 {
	d, k := m.nFeat, m.cfg.k
	x, solve, out := work[:8*d], work[8*d:16*d], work[16*d:]
	a, b, c, e := rows[0][:d], rows[1][:d], rows[2][:d], rows[3][:d]
	f, g, h, t := rows[4][:d], rows[5][:d], rows[6][:d], rows[7][:d]
	for j, v := range a {
		dst := x[8*j:][:8]
		dst[0], dst[1], dst[2], dst[3] = v, b[j], c[j], e[j]
		dst[4], dst[5], dst[6], dst[7] = f[j], g[j], h[j], t[j]
	}
	const log2pi = 1.8378770664093453
	dlog2pi := float64(d) * log2pi
	var q [8]float64
	for c := range k {
		mean := m.Means[c][:d]
		if m.cfg.covariance == GMMDiag {
			gmmQuad8(&x[0], &mean[0], &m.invCov[c][0], nil, nil, &q[0], d)
		} else {
			// Fit allocates the entire d-by-d factor in one contiguous slab.
			gmmQuad8(&x[0], &mean[0], &m.invCholDiag[c][0], &m.chol[c][0][0], &solve[0], &q[0], d)
		}
		for r, sq := range q {
			density := -0.5*(dlog2pi+sq) - m.logDetHalf[c]
			out[r*k+c] = logW[c] + density
		}
	}
	return out
}
