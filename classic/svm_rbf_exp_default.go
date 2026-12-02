//go:build !(arm64 && goexperiment.simd)

package classic

import "math"

func rbfExp(dst []float64, scale float64) {
	for i, v := range dst {
		dst[i] = math.Exp(scale * v)
	}
}
