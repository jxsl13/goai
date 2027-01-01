//go:build !arm64

package nn

import "github.com/jxsl13/goai/tensor"

func (mixedUpdate) directHalfPrefix(*tensor.Tensor, *tensor.Tensor, int, int) int       { return 0 }
func grokfastPrefix[T float32 | float64]([]T, []T, []float64, []T, *grokfastUpdate) int { return 0 }
