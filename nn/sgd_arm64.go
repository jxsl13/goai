package nn

import "github.com/jxsl13/goai/internal/parallel"

func sgdVectorEligible(n int, momentum bool) bool {
	// The largest parallel momentum updates ran faster with the scalar loop.
	const momentumLimit = 1 << 20
	return !momentum || n < momentumLimit || parallel.Workers() == 1
}

//go:noescape
func sgdF64StepNEON(p, grad, velocity *float64, n int, lr, momentum float64) (done int)

//go:noescape
func sgdF32StepNEON(p, grad *float32, velocity *float64, n int, lr, momentum float64) (done int)

func sgdF64VectorPrefix(p, g, vel []float64, lo, hi int, lr, momentum float64) int {
	if hi-lo < 64 {
		return 0
	}
	var velocity *float64
	if vel != nil {
		velocity = &vel[lo]
	}
	return sgdF64StepNEON(&p[lo], &g[lo], velocity, (hi-lo)&^3, lr, momentum)
}

func sgdF32VectorPrefix(p, g []float32, vel []float64, lo, hi int, lr, momentum float64) int {
	if hi-lo < 64 {
		return 0
	}
	var velocity *float64
	if vel != nil {
		velocity = &vel[lo]
	}
	return sgdF32StepNEON(&p[lo], &g[lo], velocity, (hi-lo)&^3, lr, momentum)
}
