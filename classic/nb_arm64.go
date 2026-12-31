//go:build !purego && !race

package classic

//go:noescape
func nbScorePairs(out *[4]float64, rows *[]float64, theta, norm, inv *float64, pairs int, prior float64)

//go:noescape
func nbMeanRows(global, local *float64, rows *[]float64, labels *int, n, d, start, width int)

//go:noescape
func nbVarianceRows(global, local, mean, theta *float64, rows *[]float64, labels *int, n, d, start, width int)

const nbVectorFit = true

func nbMeans(x [][]float64, yi []int, theta [][]float64, mean []float64, lo, hi int) int {
	width := (hi - lo) &^ 3
	if width > 0 {
		nbMeanRows(&mean[lo], &theta[0][lo], &x[0], &yi[0], len(x), len(mean), lo, width)
	}
	return lo + width
}

func nbVariances(x [][]float64, yi []int, theta, sigma [][]float64, mean, variance []float64, lo, hi int) int {
	width := (hi - lo) &^ 3
	if width > 0 {
		nbVarianceRows(&variance[lo], &sigma[0][lo], &mean[lo], &theta[0][lo], &x[0], &yi[0], len(x), len(mean), lo, width)
	}
	return lo + width
}

func nbScore4(x [][]float64, theta, norm, inv []float64, prior float64) (out [4]float64) {
	d := len(theta)
	if d < 8 {
		return nbScalar4(x, theta, norm, inv, prior)
	}
	nbScorePairs(&out, &x[0], &theta[0], &norm[0], &inv[0], d/2, prior)
	if d%2 != 0 {
		j := d - 1
		for i := range out {
			v := x[i][j] - theta[j]
			out[i] += norm[j] - .5*v*v*inv[j]
		}
	}
	return
}
