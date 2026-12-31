package classic

import (
	"math"
	"runtime"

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

func predictSoftmaxRows(rows [][]float64, data []float64, x [][]float64, w, b []float64) {
	n, k := len(x), len(b)

	// Fitted models fix their last coefficient column at zero. Inspect
	// the current weights because callers can also supply custom models.
	width := k
	if n >= 8 && k >= 3 && k%2 != 0 {
		width--
		for j := k - 1; j < len(w); j += k {
			if w[j] != 0 {
				width = k
				break
			}
		}
	}
	if n*(len(w)+4*k) < 1<<14 || runtime.GOMAXPROCS(0) == 1 {
		softmaxPredictRange(rows, data, x, w, b, width, 0, n)
		return
	}
	// Assign complete groups of four. Only the last worker has a tail.
	const chunk = 4
	parallel.Rows((n+chunk-1)/chunk, func(lo, hi int) {
		softmaxPredictRange(rows, data, x, w, b, width, lo*chunk, min(n, hi*chunk))
	})
}

func softmaxPredictRange(rows [][]float64, data []float64, x [][]float64, w, b []float64, width, lo, hi int) {
	k := len(b)
	batchEnd := lo + softmaxBatch(data[lo*k:hi*k], x[lo:hi], w, k, width)
	for i := lo; i < hi; i++ {
		pr := data[i*k : (i+1)*k : (i+1)*k]
		// Any nonfinite feature also makes the first dot nonfinite.
		// Replay so zero times infinity still propagates to the result.
		if i >= batchEnd || width < k && !(math.Abs(pr[0]) < math.Inf(1)) {
			softmaxLogits(pr, x[i], w)
		} else if width < k {
			pr[k-1] = 0
		}
		if k == 2 {
			pr[0] += b[0]
			pr[1] += b[1]
			scale := 1 / simd.ExpSumF64(pr, pr, max(pr[0], pr[1]))
			pr[0] *= scale
			pr[1] *= scale
			if rows != nil {
				rows[i] = pr
			}
			continue
		}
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
		if rows != nil {
			rows[i] = pr
		}
	}
}

// Accumulate four observations against the same coefficients, with one
// reference-class slot at the end of each output row.
func softmaxTrain4(dst, x, theta []float64, stride, m, k int) {
	a, b, c, d := x[:m], x[stride:][:m], x[2*stride:][:m], x[3*stride:][:m]
	switch k {
	case 2:
		var s00, s10, s20, s30 float64
		for i, v := range a {
			w := theta[i]
			s00 += v * w
			s10 += b[i] * w
			s20 += c[i] * w
			s30 += d[i] * w
		}
		dst[0] = s00
		dst[2] = s10
		dst[4] = s20
		dst[6] = s30

	case 3:
		var s00, s01 float64
		var s10, s11 float64
		var s20, s21 float64
		var s30, s31 float64
		for i, v := range a {
			w := theta[i*2:][:2]
			s00 += v * w[0]
			s01 += v * w[1]
			s10 += b[i] * w[0]
			s11 += b[i] * w[1]
			s20 += c[i] * w[0]
			s21 += c[i] * w[1]
			s30 += d[i] * w[0]
			s31 += d[i] * w[1]
		}
		dst[0], dst[1] = s00, s01
		dst[3], dst[4] = s10, s11
		dst[6], dst[7] = s20, s21
		dst[9], dst[10] = s30, s31

	case 5:
		var s00, s01, s02, s03 float64
		var s10, s11, s12, s13 float64
		var s20, s21, s22, s23 float64
		var s30, s31, s32, s33 float64
		for i, v := range a {
			w := theta[i*4:][:4]
			s00 += v * w[0]
			s01 += v * w[1]
			s02 += v * w[2]
			s03 += v * w[3]
			s10 += b[i] * w[0]
			s11 += b[i] * w[1]
			s12 += b[i] * w[2]
			s13 += b[i] * w[3]
			s20 += c[i] * w[0]
			s21 += c[i] * w[1]
			s22 += c[i] * w[2]
			s23 += c[i] * w[3]
			s30 += d[i] * w[0]
			s31 += d[i] * w[1]
			s32 += d[i] * w[2]
			s33 += d[i] * w[3]
		}
		dst[0], dst[1], dst[2], dst[3] = s00, s01, s02, s03
		dst[5], dst[6], dst[7], dst[8] = s10, s11, s12, s13
		dst[10], dst[11], dst[12], dst[13] = s20, s21, s22, s23
		dst[15], dst[16], dst[17], dst[18] = s30, s31, s32, s33
	}
}

// Group observations so one gradient load serves four updates. For
// nonfinite input retain the scalar path that skips zero multipliers.
func softmaxGradient(sums, xaFlat, probFlat []float64, y []int, xaStride, k, c int, finite bool) {
	n, mAug := len(y), len(sums)
	clear(sums)
	i := 0
	if finite {
		for ; i+4 <= n; i += 4 {
			pr := probFlat[i*k:][:4*k]
			g0, g1, g2, g3 := pr[c], pr[k+c], pr[2*k+c], pr[3*k+c]
			if y[i] == c {
				g0--
			}
			if y[i+1] == c {
				g1--
			}
			if y[i+2] == c {
				g2--
			}
			if y[i+3] == c {
				g3--
			}
			rows := xaFlat[i*xaStride:][:4*xaStride]
			a, b, d, e := rows[:mAug], rows[xaStride:][:mAug], rows[2*xaStride:][:mAug], rows[3*xaStride:][:mAug]
			for j, v := range sums {
				v += a[j] * g0
				v += b[j] * g1
				v += d[j] * g2
				sums[j] = v + e[j]*g3
			}
		}
	}
	for ; i < n; i++ {
		yi := y[i]
		g := probFlat[i*k+c]
		if c == yi {
			g--
		}
		if g != 0 {
			row := xaFlat[i*xaStride:][:mAug]
			for a, x := range row {
				sums[a] += g * x
			}
		}
	}
}
