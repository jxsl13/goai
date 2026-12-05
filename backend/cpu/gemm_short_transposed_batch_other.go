//go:build !goexperiment.simd || (!amd64 && !arm64) || (darwin && arm64 && cgo)

package cpu

import "github.com/jxsl13/goai/tensor"

func matmulBatchedTransposedSIMDF32(a, b, out *tensor.Tensor, m, k, n int) bool { return false }
