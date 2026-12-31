//go:build !arm64 || purego || race

package linalg

func projectFour(dst, q, b []float64, m, n, cols, width int) int {
	j := 0
	for ; j+4 <= width; j += 4 {
		var a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3 float64
		for t := range m {
			a := (*[4]float64)(q[t*n:])
			v := (*[4]float64)(b[t*cols+j:])
			a0 += a[0] * v[0]
			a1 += a[0] * v[1]
			a2 += a[0] * v[2]
			a3 += a[0] * v[3]
			b0 += a[1] * v[0]
			b1 += a[1] * v[1]
			b2 += a[1] * v[2]
			b3 += a[1] * v[3]
			c0 += a[2] * v[0]
			c1 += a[2] * v[1]
			c2 += a[2] * v[2]
			c3 += a[2] * v[3]
			d0 += a[3] * v[0]
			d1 += a[3] * v[1]
			d2 += a[3] * v[2]
			d3 += a[3] * v[3]
		}
		*(*[4]float64)(dst[j:]) = [4]float64{a0, a1, a2, a3}
		*(*[4]float64)(dst[cols+j:]) = [4]float64{b0, b1, b2, b3}
		*(*[4]float64)(dst[2*cols+j:]) = [4]float64{c0, c1, c2, c3}
		*(*[4]float64)(dst[3*cols+j:]) = [4]float64{d0, d1, d2, d3}
	}
	return j
}
