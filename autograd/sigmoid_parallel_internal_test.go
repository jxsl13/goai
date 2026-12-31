package autograd

import (
	"math"
	"testing"
)

func TestSigmoidGradientWorkerBoundary(t *testing.T) {
	for _, n := range []int{1<<17 - 1, 1 << 17, 1<<17 + 1} {
		y, g, d := make([]float64, n), make([]float64, n), make([]float64, n)
		fy, fg, fd := make([]float32, n), make([]float32, n), make([]float32, n)
		for i := range n {
			y[i], g[i] = float64(i%97)/96, float64(i%173-86)/32
			fy[i], fg[i] = float32(y[i]), float32(g[i])
		}
		sigmoidGradient(d, y, g)
		sigmoidGradient(fd, fy, fg)
		for i := range n {
			if math.Float64bits(d[i]) != math.Float64bits(g[i]*y[i]*(1-y[i])) {
				t.Fatalf("FP64 n=%d at %d", n, i)
			}
			v := float64(fy[i])
			if math.Float32bits(fd[i]) != math.Float32bits(float32(float64(fg[i])*v*(1-v))) {
				t.Fatalf("FP32 n=%d at %d", n, i)
			}
		}
	}
}
