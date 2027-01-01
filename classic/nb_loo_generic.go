//go:build !arm64 || purego || race

package classic

func nbFoldDistance(x, mean, inv []float64) float64 {
	var a, b, c, d float64
	for len(inv) >= 4 {
		u, v, w, z := x[0]-mean[0], x[1]-mean[1], x[2]-mean[2], x[3]-mean[3]
		a += u * u * inv[0]
		b += v * v * inv[1]
		c += w * w * inv[2]
		d += z * z * inv[3]
		x, mean, inv = x[4:], mean[4:], inv[4:]
	}
	for j, q := range inv {
		v := x[j] - mean[j]
		a += v * v * q
	}
	return (a + b) + (c + d)
}
