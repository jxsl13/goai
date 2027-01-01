//go:build !purego && !race

package classic

func pressLeverages(out []float64, x [][]float64, lower, inv []float64) int {
	d := len(inv) - 1
	var packed, solve [8 * (pressMax + 1)]float64
	var zero [pressMax + 1]float64
	for j := range 8 {
		packed[d*8+j] = 1
	}
	i := 0
	for ; i+8 <= len(x); i += 8 {
		gmmPack8(&packed[0], &x[i], d/2)
		if d%2 != 0 {
			for j := range 8 {
				packed[(d-1)*8+j] = x[i+j][d-1]
			}
		}
		gmmQuad8(&packed[0], &zero[0], &inv[0], &lower[0], &solve[0], &out[i], d+1)
	}
	return i
}
