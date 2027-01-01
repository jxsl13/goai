//go:build !purego

package classic

import "math"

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

//go:noescape
func gmmPack8(dst *float64, rows *[]float64, pairs int)

// Pack eight observations feature-major. In the triangular solve each
// coefficient can then serve all eight rows, in the same subtraction order
// as the scalar code. The returned joint scores are sample-major.
func (m *GaussianMixture) logJoint8(rows [][]float64, logW, work []float64) []float64 {
	d, k := m.nFeat, m.cfg.k
	x, solve, out := work[:8*d], work[8*d:16*d], work[16*d:]
	gmmPack8(&x[0], &rows[0], d/2)
	if d%2 != 0 {
		for i, row := range rows {
			x[8*(d-1)+i] = row[d-1]
		}
	}
	const log2pi = 1.8378770664093453
	dlog2pi := float64(d) * log2pi
	var q [8]float64
	c := 0
	if m.cfg.covariance == GMMDiag {
		var pair [16]float64
		for ; c+2 <= k; c += 2 {
			a, b := m.Means[c][:d], m.Means[c+1][:d]
			gmmDiagPair(&x[0], &a[0], &b[0], &m.invCov[c][0], &m.invCov[c+1][0], &pair[0], d)
			for r := range 8 {
				out[r*k+c] = logW[c] + (-0.5*(dlog2pi+pair[r]) - m.logDetHalf[c])
				out[r*k+c+1] = logW[c+1] + (-0.5*(dlog2pi+pair[r+8]) - m.logDetHalf[c+1])
			}
		}
	}
	for ; c < k; c++ {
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

//go:noescape
func gmmDiagPair(x, a, b, invA, invB, quad *float64, d int)

// The header holds eight lanes each of zero quadratics, cancellation
// thresholds, log determinants and log weights. For four lanes one
// transpose combines means and inverse variances. Eight lanes need
// two separate transposes. Pad unused lanes by repeating component 0.
// Repack on each call because the exported means can change.
func (m *GaussianMixture) csrPanel(entries int, zero, logW []float64, dlog float64) *gmmScratch {
	k, d := m.cfg.k, m.nFeat
	if k < 3 || k > 8 || d > 4096 || entries < 8*d {
		return nil
	}
	width := (k + 3) &^ 3
	sc := getGMMScratch(0, 0)
	sc.tile = gmmFit(sc.tile, 34+2*width*d)
	clear(sc.tile[:32])
	sc.tile[32], sc.tile[33] = dlog, -0.5
	var means, precisions [8][]float64
	for lane := range width {
		c := lane
		if c >= k {
			c = 0
		}
		if !(zero[c] <= math.MaxFloat64) {
			putGMMScratch(sc)
			return nil
		}
		sc.tile[lane], sc.tile[8+lane] = zero[c], zero[c]*1e-4
		sc.tile[16+lane], sc.tile[24+lane] = m.logDetHalf[c], logW[c]
		means[lane] = m.Means[c][:d]
		precisions[lane] = m.invCov[c][:d]
	}
	data := sc.tile[34:]
	if width == 4 {
		copy(means[4:], precisions[:4])
	} else {
		gmmTranspose(data[8*d:], &precisions, d)
	}
	gmmTranspose(data, &means, d)
	return sc
}

func gmmTranspose(dst []float64, rows *[8][]float64, d int) {
	if d >= 2 {
		gmmPack8(&dst[0], &rows[0], d/2)
	}
	if d%2 != 0 {
		for i, r := range rows {
			dst[8*(d-1)+i] = r[d-1]
		}
	}
}

//go:noescape
func gmmPanelSums(out *[8]float64, panel, inv *float64, cols *int, values *float64, count, width int) bool

func gmmPanelJoint(dst, panel []float64, q csrRow) bool {
	if len(q.cols) == 0 {
		return false
	}
	var sums [8]float64
	// Only the eight-lane kernel uses the separate precision panel.
	inv := panel[34:]
	if len(dst) > 4 {
		inv = inv[len(inv)/2:]
	}
	if !gmmPanelSums(&sums, &panel[0], &inv[0], &q.cols[0], &q.vals[0], len(q.cols), (len(dst)+3)&^3) {
		return false
	}
	copy(dst, sums[:len(dst)])
	return true
}
