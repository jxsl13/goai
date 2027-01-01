//go:build !purego && !race

package classic

//go:noescape
func nbFoldQuad(x, mean, inv *float64, groups int) float64

func nbFoldDistance(x, mean, inv []float64) float64 {
	n := len(inv) &^ 7
	var sum float64
	if n > 0 {
		sum = nbFoldQuad(&x[0], &mean[0], &inv[0], n/8)
	}
	for j := n; j < len(inv); j++ {
		v := x[j] - mean[j]
		sum += v * v * inv[j]
	}
	return sum
}
