package nn

//go:noescape
func samAscend32NEON(p, grad *float32, pert *float64, scale float64, n int) (done int)

//go:noescape
func samAscend64NEON(p, grad, pert *float64, scale float64, n int) (done int)

//go:noescape
func samRestore32NEON(p *float32, pert *float64, n int) (done int)

//go:noescape
func samRestore64NEON(p, pert *float64, n int) (done int)

func samAscendPrefix[T float32 | float64](p, g []T, pert []float64, scale float64) int {
	n := min(len(p), len(g), len(pert)) &^ 7
	if n < 64 {
		return 0
	}
	if x, ok := any(p).([]float32); ok {
		y := any(g).([]float32)
		return samAscend32NEON(&x[0], &y[0], &pert[0], scale, n)
	}
	x, y := any(p).([]float64), any(g).([]float64)
	return samAscend64NEON(&x[0], &y[0], &pert[0], scale, n)
}

func samSubtractPrefix[T float32 | float64](p []T, pert []float64) int {
	n := min(len(p), len(pert)) &^ 7
	if n < 64 {
		return 0
	}
	if x, ok := any(p).([]float32); ok {
		return samRestore32NEON(&x[0], &pert[0], n)
	}
	x := any(p).([]float64)
	return samRestore64NEON(&x[0], &pert[0], n)
}
