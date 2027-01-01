//go:build !purego && !race

package classic

//go:noescape
func gmmMomentRows(dst, mean *float64, x, resp *[]float64, n, d, c int) float64

func gmmMoment(dst, mean []float64, x, resp [][]float64, c int) float64 {
	if len(dst) < 4 || len(x) == 0 {
		return gmmMomentScalar(dst, mean, x, resp, c)
	}
	var mu *float64
	if mean != nil {
		mu = &mean[0]
	}
	return gmmMomentRows(&dst[0], mu, &x[0], &resp[0], len(x), len(dst), c)
}

//go:noescape
func gramCov4x8(dst, centered, weighted *float64, n, d, first, last int)

//go:noescape
func gmmPackMoments(raw, weighted, mean *float64, rows, resp *[]float64, n, d, c int)

// Stream centered and weighted observations through a lower-triangle
// update. Every coefficient accumulates in sample order. Values computed
// above the diagonal are overwritten when updateFull mirrors the result.
func (m *GaussianMixture) tiledCovariance(x, resp [][]float64, c int) bool {
	d := m.nFeat
	// Bound pooled storage and work per uninterrupted assembly call.
	if d < 16 || d > 512 || d%8 != 0 || len(x) < 32 {
		return false
	}
	// The packed triangle skips zero weights. Sample the first batch
	// to favor it for sparse components, including hard initialization.
	zeros := 0
	for _, r := range resp[:32] {
		if r[c] == 0 {
			zeros++
		}
	}
	if zeros >= 16 {
		return false
	}
	batch := 32
	if d <= 64 {
		batch = 64
	}
	sc := getGMMScratch(m.cfg.k, d)
	defer putGMMScratch(sc)
	sc.tile = gmmFit(sc.tile, 2*batch*d)
	a, b := sc.tile[:batch*d], sc.tile[batch*d:]
	mean := m.Means[c][:d]
	for lo := 0; lo < len(x); lo += batch {
		n := min(batch, len(x)-lo)
		gmmPackMoments(&a[0], &b[0], &mean[0], &x[lo], &resp[lo], n, d, c)
		gramCov4x8(&m.cov[c][0], &a[0], &b[0], n, d, 0, d)
	}
	return true
}
