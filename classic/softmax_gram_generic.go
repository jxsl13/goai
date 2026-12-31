//go:build !arm64 || purego || race

package classic

func weightedGram4(dst, x []float64, stride, first, last int, w *[4]float64) {
	a, b, c, d := x[:stride], x[stride:2*stride], x[2*stride:3*stride], x[3*stride:]
	for i := first; i < last; i++ {
		p, q, r, s := w[0]*a[i], w[1]*b[i], w[2]*c[i], w[3]*d[i]
		start := i &^ 3
		row := dst[:stride-start]
		for j, v := range row {
			t := start + j
			v += p * a[t]
			v += q * b[t]
			v += r * c[t]
			row[j] = v + s*d[t]
		}
		dst = dst[len(row):]
	}
}
