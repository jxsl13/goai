//go:build !darwin

package nn

import "github.com/jxsl13/goai/tensor"

func (mixedUpdate) sgdBF16Prefix(*tensor.Tensor, *tensor.Tensor, int, int) int { return 0 }
