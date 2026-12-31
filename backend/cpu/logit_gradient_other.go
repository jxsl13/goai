//go:build !darwin || !arm64 || goexperiment.simd

package cpu

import "github.com/jxsl13/goai/tensor"

func logitGradientAMX(_, _, _ *tensor.Tensor, _, _, _ int) bool { return false }
