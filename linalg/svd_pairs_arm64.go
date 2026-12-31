//go:build !purego && !race

package linalg

func rotatePairs(a, b []float64, c, s float64) int {
	n := len(a) &^ 7
	if n > 0 {
		rotateJacobi8(&a[0], &b[0], n, c, s)
	}
	return n
}

//go:noescape
func rotateJacobi8(a, b *float64, n int, c, s float64)

//go:noescape
func svdSweep16(data *float64, stride int, pairs *float64, count int)

func sweepPrefix(data []float64, n, width int, pairs []float64) int {
	end := width &^ 15
	for j := 0; j < end; j += 16 {
		svdSweep16(&data[j], n, &pairs[0], len(pairs)/2)
	}
	if width-end >= 8 {
		a := data[end:]
		for i := 0; i < len(pairs); i += 2 {
			rotateJacobi8(&a[0], &a[n], 8, pairs[i], -pairs[i+1])
			a = a[n:]
		}
		end += 8
	}
	return end
}
