//go:build arm64 && goexperiment.simd

package classic

import "github.com/jxsl13/goai/internal/simd"

func rbfExp(dst []float64, scale float64) {
	simd.ExpScaledF64(dst, dst, scale)
}
