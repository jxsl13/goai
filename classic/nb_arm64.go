//go:build !purego && !race

package classic

import (
	"math"
	"sync"
)

var nbWidePool sync.Pool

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

//go:noescape
func nbPack8(dst *float64, rows *[]float64, pairs int)

//go:noescape
func nbTile16(out, packed, theta, norm, inv, prior *float64, d, k int, classes, labels *int, best *float64, safe int)

// scoreTiles consumes complete tiles and returns the first unprocessed
// row. Parameters and outputs use contiguous storage. Input rows may
// have separate backing arrays.
func (m *GaussianNB) scoreTiles(x [][]float64, rows []float64, labels []int, first, stop int) int {
	var local [16 * nbTileFeatures]float64
	packed := local[:]
	if m.nFeat > nbTileFeatures {
		p, _ := nbWidePool.Get().(*[16 * nbWideFeatures]float64)
		if p == nil {
			p = new([16 * nbWideFeatures]float64)
		}
		defer nbWidePool.Put(p)
		packed = p[:]
	}
	var best [16]float64
	d, k := m.nFeat, len(m.classes)
	i := first
	for ; i+16 <= stop; i += 16 {
		nbPack8(&packed[0], &x[i], d/2)
		nbPack8(&packed[8], &x[i+8], d/2)
		if d%2 != 0 {
			for j := range 16 {
				packed[(d-1)*16+j] = x[i+j][d-1]
			}
		}
		var dst *float64
		var pred *int
		if labels == nil {
			dst = &rows[i*k]
		} else {
			for j := range best {
				best[j] = math.Inf(-1)
				labels[i+j] = m.classes[0]
			}
			pred = &labels[i]
		}
		safe := 0
		if m.halfSafe && nbHalfSafeValues(packed[:16*d]) {
			safe = 1
		}
		nbTile16(dst, &packed[0], &m.theta[0][0], &m.logNorm[0][0], &m.invSigma[0][0], &m.logPrior[0], d, k, &m.classes[0], pred, &best[0], safe)
	}
	return i
}
