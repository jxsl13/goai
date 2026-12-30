//go:build !arm64

package nn

import "github.com/jxsl13/goai/tensor"

func (mixedUpdate) bf16Prefix(*tensor.Tensor, *tensor.Tensor, int, int) int { return 0 }

func lionMixedPrefix[T float32 | float64]([]T, []T, []float64, *Lion) int { return 0 }
