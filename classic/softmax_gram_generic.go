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

// Each four-by-four tile accumulates observations in order, retaining
// the sixteen partial sums between observations.
func gramPanel4(dst, x, weights []float64, stride, first, last int) {
	for a := first; a < last; a += 4 {
		width := stride - a
		p, q, r, s := dst[:width], dst[width:][:width], dst[2*width:][:width], dst[3*width:][:width]
		for b := 0; b < width; b += 4 {
			s00, s01, s02, s03 := p[b], p[b+1], p[b+2], p[b+3]
			s10, s11, s12, s13 := q[b], q[b+1], q[b+2], q[b+3]
			s20, s21, s22, s23 := r[b], r[b+1], r[b+2], r[b+3]
			s30, s31, s32, s33 := s[b], s[b+1], s[b+2], s[b+3]
			for t, w := range weights {
				row := x[t*stride+a:][:width]
				u := (*[4]float64)(row)
				v := (*[4]float64)(row[b:])
				w0, w1, w2, w3 := w*u[0], w*u[1], w*u[2], w*u[3]
				s00 += w0 * v[0]
				s01 += w0 * v[1]
				s02 += w0 * v[2]
				s03 += w0 * v[3]
				s10 += w1 * v[0]
				s11 += w1 * v[1]
				s12 += w1 * v[2]
				s13 += w1 * v[3]
				s20 += w2 * v[0]
				s21 += w2 * v[1]
				s22 += w2 * v[2]
				s23 += w2 * v[3]
				s30 += w3 * v[0]
				s31 += w3 * v[1]
				s32 += w3 * v[2]
				s33 += w3 * v[3]
			}
			p[b], p[b+1], p[b+2], p[b+3] = s00, s01, s02, s03
			q[b], q[b+1], q[b+2], q[b+3] = s10, s11, s12, s13
			r[b], r[b+1], r[b+2], r[b+3] = s20, s21, s22, s23
			s[b], s[b+1], s[b+2], s[b+3] = s30, s31, s32, s33
		}
		dst = dst[4*width:]
	}
}

func solveGram(h [][]float64, b, x []float64, stride int) error { return cholSolveTo(h, b, h, x) }
