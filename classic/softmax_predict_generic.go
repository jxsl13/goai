//go:build !arm64 || purego || race

package classic

// Accumulate two classes across four observations. Each dot product
// keeps its original feature order.
func softmaxBatch(dst []float64, x [][]float64, w []float64, k, width int) int {
	if width < 2 || width%2 != 0 || len(x) < 4 || len(x[0]) < 8 {
		return 0
	}
	n := len(x) &^ 3
	for i := 0; i < n; i += 4 {
		a, b, d, e := x[i], x[i+1], x[i+2], x[i+3]
		for c := 0; c < width; c += 2 {
			var a0, a1, b0, b1, d0, d1, e0, e1 float64
			p := c
			for j, v := range a {
				z := w[p:][:2]
				a0 += v * z[0]
				a1 += v * z[1]
				b0 += b[j] * z[0]
				b1 += b[j] * z[1]
				d0 += d[j] * z[0]
				d1 += d[j] * z[1]
				e0 += e[j] * z[0]
				e1 += e[j] * z[1]
				p += k
			}
			off := i*k + c
			dst[off], dst[off+1] = a0, a1
			dst[off+k], dst[off+k+1] = b0, b1
			dst[off+2*k], dst[off+2*k+1] = d0, d1
			dst[off+3*k], dst[off+3*k+1] = e0, e1
		}
	}
	return n
}
