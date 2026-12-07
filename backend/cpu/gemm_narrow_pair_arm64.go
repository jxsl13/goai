package cpu

//go:noescape
func gemvPairF32NEON(u, v, a *float32, first, second *float64, k, stride, rows int)

//go:noescape
func gemvPairF64NEON(u, v, a, first, second *float64, k, stride, rows int)

func gemvPairF64Prefix[T float32 | float64](u, v, a []T, first, second []float64, k, stride, lo, hi int) int {
	const tile = 16
	done := (hi - lo) &^ (tile - 1)
	if done == 0 {
		return 0
	}
	if a32, ok := any(a).([]float32); ok {
		u32, v32 := any(u).([]float32), any(v).([]float32)
		gemvPairF32NEON(&u32[0], &v32[0], &a32[lo], &first[0], &second[0], k, stride, done)
	} else {
		a64, u64, v64 := any(a).([]float64), any(u).([]float64), any(v).([]float64)
		gemvPairF64NEON(&u64[0], &v64[0], &a64[lo], &first[0], &second[0], k, stride, done)
	}
	return done
}
