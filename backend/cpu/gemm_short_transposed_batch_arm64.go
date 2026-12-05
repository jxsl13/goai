//go:build goexperiment.simd && (!darwin || !cgo)

package cpu

import "github.com/jxsl13/goai/tensor"

func matmulBatchedTransposedSIMDF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	return matmulBatchedTransposedNeonF32(a, b, out, m, k, n)
}
