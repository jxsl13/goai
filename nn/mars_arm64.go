package nn

//go:noescape
func mars32NEON(p, grad *float32, m, v, prev, rates *float64, n int) (done int)

//go:noescape
func mars64NEON(p, grad, m, v, prev, rates *float64, n int) (done int)

func marsPrefix[T float32 | float64](p, g []T, m, v, prev []float64, r *marsUpdate) int {
	n := min(len(p), len(g), len(m), len(v), len(prev)) &^ 3
	if n < 64 || r.factor == 0 {
		return 0
	}
	rates := [...]float64{r.b1, r.b2, r.c1, r.c2, r.lr, r.decay, r.eps, r.factor, r.scale, 1 - r.b1, 1 - r.b2}
	if a, ok := any(p).([]float32); ok {
		b := any(g).([]float32)
		return mars32NEON(&a[0], &b[0], &m[0], &v[0], &prev[0], &rates[0], n)
	}
	a, b := any(p).([]float64), any(g).([]float64)
	return mars64NEON(&a[0], &b[0], &m[0], &v[0], &prev[0], &rates[0], n)
}
