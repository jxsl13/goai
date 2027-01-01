package classic

import (
	"github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/internal/parallel"
)

const pcaTallLimit = 96

// For tall inputs with few features the covariance fits in cache.
// Give each worker a band of the lower triangle and accumulate four
// observations together, preserving sample order within each entry.
func pcaTall(x [][]float64, mean []float64, k int) ([]float64, [][]float64) {
	n, d := len(x), len(mean)
	stride := (d + 3) &^ 3
	data := make([]float64, d*stride)
	cov := make([][]float64, d)
	for i := range d {
		cov[i] = data[i*stride : i*stride+d : i*stride+d]
	}
	cuts := triangularBands(d, min(d, parallel.Workers()))
	parallel.Rows(len(cuts)-1, func(lo, hi int) {
		first, last := d-cuts[hi], d-cuts[lo]
		var block [4][pcaTallLimit]float64
		a, b, c, e := &block[0], &block[1], &block[2], &block[3]
		r := 0
		for ; r+4 <= n; r += 4 {
			x0, x1, x2, x3 := x[r][:last], x[r+1][:last], x[r+2][:last], x[r+3][:last]
			for j, m := range mean[:last] {
				a[j], b[j], c[j], e[j] = x0[j]-m, x1[j]-m, x2[j]-m, x3[j]-m
			}
			pcaAccumulate(data, stride, &block, first, last)
		}
		for ; r < n; r++ {
			row := x[r]
			for i := first; i < last; i++ {
				dst := cov[i][:i+1]
				for j := range dst {
					dst[j] += (row[i] - mean[i]) * (row[j] - mean[j])
				}
			}
		}
	})
	return pcaFromLower(cov, n, k)
}

func pcaFromLower(cov [][]float64, n, k int) ([]float64, [][]float64) {
	for i, row := range cov {
		for j := 0; j <= i; j++ {
			row[j] /= float64(n - 1)
			cov[j][i] = row[j]
		}
	}
	return linalg.SymEigTop(cov, k)
}

func pcaAccumulate(data []float64, stride int, block *[4][pcaTallLimit]float64, first, last int) {
	accumulateGram4(data, stride, block[0][:], block[1][:], block[2][:], block[3][:], first, last)
}
