package linalg

// Consecutive dense reflectors grow by one row. Compute the next
// dot products while writing this update, reusing each panel load.
// The final panel row only contributes to the new dot products.
func projectDense(panel, z []float64, n, from int) {
	const lanes = basisWidth
	var dots [16]float64
	for i, v := range z[from*n:][:from] {
		for c, a := range panel[i*lanes:][:lanes] {
			dots[c] += v * a
		}
	}
	for i := from; i < n-1; i++ {
		v := z[(i+1)*n:][:i+1]
		scale := scaledReflector(z, n, i)
		if useEigenPanels {
			projectNext16(&panel[0], &v[0], &scale[0], &dots[0], i)
		} else {
			a, b, c, d := dots[0], dots[1], dots[2], dots[3]
			var s, t, u, w float64
			for j, y := range scale {
				r := panel[4*j:][:4]
				r[0] -= y * a
				r[1] -= y * b
				r[2] -= y * c
				r[3] -= y * d
				x := v[j]
				s += r[0] * x
				t += r[1] * x
				u += r[2] * x
				w += r[3] * x
			}
			r := panel[4*i:][:4]
			dots[0], dots[1], dots[2], dots[3] = s+r[0]*v[i], t+r[1]*v[i], u+r[2]*v[i], w+r[3]*v[i]
		}
	}
	for j, y := range scaledReflector(z, n, n-1) {
		r := panel[j*lanes:][:lanes]
		for c, v := range dots[:lanes] {
			r[c] -= v * y
		}
	}
}
