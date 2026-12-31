//go:build !purego && !race

package classic

//go:noescape
func softmaxDot4(dst *float64, rows *[]float64, w *float64, d, k, width int)

func softmaxBatch(dst []float64, x [][]float64, w []float64, k, width int) int {
	if width < 2 || len(x) < 4 || len(x[0]) < 8 || len(x[0]) > 1<<16 {
		return 0
	}
	n := len(x) &^ 3
	for c := 0; c < width; {
		// For an odd custom weight matrix, overlap the preceding column
		// so the last pair stays inside every row.
		size := 2
		switch {
		case width-c >= 8:
			size = 8
		case width-c >= 4:
			size = 4
		case width-c == 1:
			c--
		}
		for i := 0; i < n; i += 4 {
			softmaxDot4(&dst[i*k+c], &x[i], &w[c], len(x[0]), k, size)
		}
		c += size
	}
	return n
}
