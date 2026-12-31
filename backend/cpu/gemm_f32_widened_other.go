//go:build !arm64 || goexperiment.simd

package cpu

import "github.com/jxsl13/goai/tensor"

func matmulWidenedF32(_, _, _ *tensor.Tensor, _, _, _ int) bool { return false }

func matmulWidenedF32AMX(_, _, _ *tensor.Tensor, _, _, _ int) bool { return false }
