package nn

//go:noescape
func adEMAMix32NEON(p, grad *float32, m1, m2, v, rates *float64, n int) (done int)

//go:noescape
func adEMAMix64NEON(p, grad *float64, m1, m2, v, rates *float64, n int) (done int)

//go:noescape
func adEMAMixNative32NEON(p, grad *float32, m1, m2, v, rates *float64, n int) (done int)

//go:noescape
func adEMAMixNative64NEON(p, grad *float64, m1, m2, v, rates *float64, n int) (done int)

// Stop before the first group with a NaN result so the scalar loop
// handles its payloads, along with any partial group at the end.
func adEMAMixPrefix[T float32 | float64](p, g []T, m1, m2, v []float64, a *AdEMAMix, ibc1, ibc2 float64, native bool) int {
	n := min(len(p), len(g), len(m1), len(m2), len(v)) &^ 3
	if n < 64 {
		return 0
	}
	rates := [...]float64{a.Beta1, a.Beta2, a.Beta3, 1 - a.Beta1, 1 - a.Beta2, 1 - a.Beta3, ibc1, ibc2, a.Alpha, a.Eps, a.WeightDecay, a.LR}
	if x, ok := any(p).([]float32); ok {
		y := any(g).([]float32)
		if native {
			return adEMAMixNative32NEON(&x[0], &y[0], &m1[0], &m2[0], &v[0], &rates[0], n)
		}
		return adEMAMix32NEON(&x[0], &y[0], &m1[0], &m2[0], &v[0], &rates[0], n)
	}
	x, y := any(p).([]float64), any(g).([]float64)
	if native {
		return adEMAMixNative64NEON(&x[0], &y[0], &m1[0], &m2[0], &v[0], &rates[0], n)
	}
	return adEMAMix64NEON(&x[0], &y[0], &m1[0], &m2[0], &v[0], &rates[0], n)
}
