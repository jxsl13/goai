package cpu

//go:noescape
func retentionEightNEON(q, k, v, out *float32, state *float64, rows, pairs, qstep, vstep int, gamma float64)

func retentionEight(q, k, v, out []float32, state []float64, l, kd, vd, col, start, step int, gamma float64) bool {
	for first := 0; first < l; first += 128 {
		t := start + step*first
		i, j := t*kd, t*vd+col
		retentionEightNEON(&q[i], &k[i], &v[j], &out[j], &state[0], min(128, l-first), kd/2, step*kd*4, step*vd*4, gamma)
	}
	return true
}
