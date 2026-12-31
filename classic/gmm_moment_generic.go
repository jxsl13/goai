//go:build !arm64 || purego || race

package classic

// Keep a feature sum local while applying four consecutive samples.
func gmmMoment(dst, mean []float64, x, resp [][]float64, c int) float64 {
	var sum float64
	d := len(dst)
	i := 0
	for ; i+4 <= len(x); i += 4 {
		a, b, u, v := x[i][:d], x[i+1][:d], x[i+2][:d], x[i+3][:d]
		r0, r1, r2, r3 := resp[i][c], resp[i+1][c], resp[i+2][c], resp[i+3][c]
		if mean == nil {
			sum += r0
			sum += r1
			sum += r2
			sum += r3
			for j, s := range dst {
				s += r0 * a[j]
				s += r1 * b[j]
				s += r2 * u[j]
				dst[j] = s + r3*v[j]
			}
		} else {
			for j, mu := range mean[:d] {
				d0, d1, d2, d3 := a[j]-mu, b[j]-mu, u[j]-mu, v[j]-mu
				s := dst[j] + r0*d0*d0
				s += r1 * d1 * d1
				s += r2 * d2 * d2
				dst[j] = s + r3*d3*d3
			}
		}
	}
	if i < len(x) {
		gmmMomentScalar(dst, mean, x[i:], resp[i:], c)
		if mean == nil {
			for ; i < len(x); i++ {
				sum += resp[i][c]
			}
		}
	}
	return sum
}

func (*GaussianMixture) tiledCovariance(_, _ [][]float64, _ int) bool { return false }
