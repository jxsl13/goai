//go:build !arm64 || purego

package classic

import "math"

const lloydPacked = false

func lloydAssign(labels []int, scores, norms []float64) bool {
	return lloydAssignScalar(labels, scores, norms)
}

func lloydAccumulate(x []float64, labels, counts []int, sums []float64, d int) {
	lloydAccumulateScalar(x, labels, counts, sums, d)
}

func lloydAccumulateRows(x [][]float64, labels, counts []int, sums []float64, d int) {
	for i, c := range labels {
		counts[c]++
		dst := sums[c*d:][:d]
		for j, v := range x[i][:d] {
			dst[j] += v
		}
	}
}

func lloydScoreFour(scores []float64, x [][]float64, ids [4]int, packed []float64, centers [][]float64, width int) {
	// Four observations share each group of four center coordinates.
	// Keep a separate accumulator per score to preserve feature order.
	d := len(x[ids[0]])
	a, b, u, v := x[ids[0]][:d], x[ids[1]][:d], x[ids[2]][:d], x[ids[3]][:d]
	c := 0
	for ; c+4 <= len(centers); c += 4 {
		p, q, r, t := centers[c][:d], centers[c+1][:d], centers[c+2][:d], centers[c+3][:d]
		var s00, s01, s02, s03 float64
		var s10, s11, s12, s13 float64
		var s20, s21, s22, s23 float64
		var s30, s31, s32, s33 float64
		for j, x0 := range a {
			x1, x2, x3 := b[j], u[j], v[j]
			s00 += x0 * p[j]
			s01 += x0 * q[j]
			s02 += x0 * r[j]
			s03 += x0 * t[j]
			s10 += x1 * p[j]
			s11 += x1 * q[j]
			s12 += x1 * r[j]
			s13 += x1 * t[j]
			s20 += x2 * p[j]
			s21 += x2 * q[j]
			s22 += x2 * r[j]
			s23 += x2 * t[j]
			s30 += x3 * p[j]
			s31 += x3 * q[j]
			s32 += x3 * r[j]
			s33 += x3 * t[j]
		}
		*(*[4]float64)(scores[c:]) = [4]float64{s00, s01, s02, s03}
		*(*[4]float64)(scores[width+c:]) = [4]float64{s10, s11, s12, s13}
		*(*[4]float64)(scores[2*width+c:]) = [4]float64{s20, s21, s22, s23}
		*(*[4]float64)(scores[3*width+c:]) = [4]float64{s30, s31, s32, s33}
	}
	for ; c < len(centers); c++ {
		var s0, s1, s2, s3 float64
		for j, cv := range centers[c] {
			s0 += a[j] * cv
			s1 += b[j] * cv
			s2 += u[j] * cv
			s3 += v[j] * cv
		}
		scores[c], scores[width+c], scores[2*width+c], scores[3*width+c] = s0, s1, s2, s3
	}
}

func lloydRankFour(out *lloydRanks, scores, norms []float64, width int) {
	for i := range 4 {
		row := scores[i*width:][:len(norms)]
		best := 0
		first, second := norms[0]-2*row[0], math.Inf(1)
		for c := 1; c < len(norms); c++ {
			v := norms[c] - 2*row[c]
			if v < first {
				best = c
			}
			second = min(second, max(first, v))
			first = min(first, v)
		}
		out.first[i], out.second[i], out.best[i] = first, second, best
	}
}

func lloydSumCluster(dst []float64, x [][]float64, ids []int) {
	for _, id := range ids {
		for j, v := range x[id][:len(dst)] {
			dst[j] += v
		}
	}
}

func lloydBitDots(_ *float64, _ *uint16, _ *float64, _, _ int) { panic("unreachable") }

func lloydSparseDots(_ *float64, _ *int, _ *float64, _, _ int, _ *float64) { panic("unreachable") }
