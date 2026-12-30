//go:build !darwin || !arm64

package nn

import "github.com/jxsl13/goai/tensor"

func unscaleHalfPrefix([]float32, []uint16, tensor.Dtype, float64) int { return 0 }
