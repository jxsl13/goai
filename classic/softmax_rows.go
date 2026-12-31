package classic

import (
	"math"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// Work across independent classes while accumulating each logit in
// ascending feature order. Training includes its intercept as a feature.
func softmaxLogits(dst, row, w []float64) {
	k := len(dst)
	c := 0
	for ; c+4 <= k; c += 4 {
		var a, b, d, e float64
		p := c
		for _, v := range row {
			z := w[p:][:4]
			a += v * z[0]
			b += v * z[1]
			d += v * z[2]
			e += v * z[3]
			p += k
		}
		dst[c], dst[c+1], dst[c+2], dst[c+3] = a, b, d, e
	}
	switch k - c {
	case 3:
		var s0, s1, s2 float64
		for i, v := range row {
			z := w[i*k+c:][:3]
			s0 += v * z[0]
			s1 += v * z[1]
			s2 += v * z[2]
		}
		dst[c], dst[c+1], dst[c+2] = s0, s1, s2
	case 2:
		var s0, s1 float64
		for i, v := range row {
			z := w[i*k+c:][:2]
			s0 += v * z[0]
			s1 += v * z[1]
		}
		dst[c], dst[c+1] = s0, s1
	case 1:
		var sum float64
		for i, v := range row {
			sum += v * w[i*k+c]
		}
		dst[c] = sum
	}
}

func predictSoftmaxRows(x [][]float64, w, b []float64) [][]float64 {
	n, k := len(x), len(b)
	rows := make([][]float64, n)
	data := make([]float64, n*k)
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			pr := data[i*k : (i+1)*k : (i+1)*k]
			softmaxLogits(pr, x[i], w)
			maxz := math.Inf(-1)
			for c, bias := range b {
				pr[c] += bias
				if pr[c] > maxz {
					maxz = pr[c]
				}
			}
			scale := 1 / simd.ExpSumF64(pr, pr, maxz)
			for c := range pr {
				pr[c] *= scale
			}
			rows[i] = pr
		}
	}
	if n*(len(w)+4*k) >= 1<<14 {
		parallel.Rows(n, work)
	} else {
		work(0, n)
	}
	return rows
}
