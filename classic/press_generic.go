//go:build !arm64 || purego || race

package classic

// Solve four independent rows in parallel with one pass over L.
func pressLeverages(out []float64, x [][]float64, lower, inv []float64) int {
	p := len(inv)
	var z [pressMax + 1][4]float64
	i := 0
	for ; i+4 <= len(x); i += 4 {
		var h0, h1, h2, h3 float64
		for j, scale := range inv {
			a, b, c, d := 1.0, 1.0, 1.0, 1.0
			if j+1 < p {
				a, b, c, d = x[i][j], x[i+1][j], x[i+2][j], x[i+3][j]
			}
			for k, l := range lower[j*p:][:j] {
				a -= l * z[k][0]
				b -= l * z[k][1]
				c -= l * z[k][2]
				d -= l * z[k][3]
			}
			a *= scale
			b *= scale
			c *= scale
			d *= scale
			z[j] = [4]float64{a, b, c, d}
			h0 += a * a
			h1 += b * b
			h2 += c * c
			h3 += d * d
		}
		out[i], out[i+1], out[i+2], out[i+3] = h0, h1, h2, h3
	}
	return i
}
