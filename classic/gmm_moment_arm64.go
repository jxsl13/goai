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
