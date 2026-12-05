//go:build !(darwin && cgo && arm64 && goexperiment.simd)

package cpu

import "github.com/jxsl13/goai/tensor"

func matmulViewsF32(a, b, out *tensor.Tensor, m, k, n int) bool { return false }
