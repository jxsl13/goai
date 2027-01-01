package nn

//go:noescape
func cautious32NEON(grad *float32, m, v, u, rates *float64, n int) (done, kept int)

//go:noescape
func cautious64NEON(grad, m, v, u, rates *float64, n int) (done, kept int)

func cautiousPrefix[T float32 | float64](grad []T, m, v, u []float64, b1, b2, lr, eps, ic1, ic2 float64) (int, int) {
	n := min(len(grad), len(m), len(v), len(u)) &^ 3
	if n < 64 {
		return 0, 0
	}
	rates := [...]float64{b1, b2, 1 - b1, 1 - b2, lr, eps, ic1, ic2}
	if g, ok := any(grad).([]float32); ok {
		return cautious32NEON(&g[0], &m[0], &v[0], &u[0], &rates[0], n)
	}
	g := any(grad).([]float64)
	return cautious64NEON(&g[0], &m[0], &v[0], &u[0], &rates[0], n)
}

//go:noescape
func cautiousApply32NEON(p *float32, u *float64, decay, scale float64, n int) (done int)

//go:noescape
func cautiousApply64NEON(p, u *float64, decay, scale float64, n int) (done int)

func cautiousApply[T float32 | float64](p []T, u []float64, decay, scale float64) int {
	n := min(len(p), len(u)) &^ 7
	if n < 64 {
		return 0
	}
	if a, ok := any(p).([]float32); ok {
		return cautiousApply32NEON(&a[0], &u[0], decay, scale, n)
	}
	a := any(p).([]float64)
	return cautiousApply64NEON(&a[0], &u[0], decay, scale, n)
}
