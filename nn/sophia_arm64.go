package nn

import "math"

//go:noescape
func sophia32NEON(p, grad *float32, m, h *float64, n int, beta, oneMinus, gamma, eps, decay, lr float64) (done int)

//go:noescape
func sophia64NEON(p, grad, m, h *float64, n int, beta, oneMinus, gamma, eps, decay, lr float64) (done int)

//go:noescape
func sophiaEMA32NEON(state *float64, estimate *float32, n int, beta, oneMinus float64) (done int)

//go:noescape
func sophiaEMA64NEON(state, estimate *float64, n int, beta, oneMinus float64) (done int)

func sophiaPrefix[T float32 | float64](p, g []T, m, h []float64, s *Sophia, decay float64) int {
	n := min(len(p), len(g), len(m), len(h)) &^ 7
	if n < 64 || !(s.Eps > 0 && s.Eps < math.Inf(1)) {
		return 0
	}
	if a, ok := any(p).([]float32); ok {
		b := any(g).([]float32)
		return sophia32NEON(&a[0], &b[0], &m[0], &h[0], n, s.Beta1, 1-s.Beta1, s.Gamma, s.Eps, decay, s.LR)
	}
	a, b := any(p).([]float64), any(g).([]float64)
	return sophia64NEON(&a[0], &b[0], &m[0], &h[0], n, s.Beta1, 1-s.Beta1, s.Gamma, s.Eps, decay, s.LR)
}

func sophiaEMAPrefix[T float32 | float64](state []float64, vals []T, beta float64) int {
	n := min(len(state), len(vals)) &^ 7
	if n < 64 {
		return 0
	}
	if v, ok := any(vals).([]float32); ok {
		return sophiaEMA32NEON(&state[0], &v[0], n, beta, 1-beta)
	}
	v := any(vals).([]float64)
	return sophiaEMA64NEON(&state[0], &v[0], n, beta, 1-beta)
}
