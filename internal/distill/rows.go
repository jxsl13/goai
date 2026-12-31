// Package distill shares row access and gradient arithmetic between the
// CPU loss and the independent tape backward pass.
package distill

import "github.com/jxsl13/goai/tensor"

// Rows returns the storage, offset and pitch of a rank-two logit matrix.
// Consecutive vocabulary entries allow each row to be read directly.
func Rows(z *tensor.Tensor) (*tensor.Storage, int, int) {
	if z.Numel() == 0 {
		return z.Storage(), 0, 0
	}
	if z.Strides()[1] != 1 || z.Strides()[0] < z.Shape()[1] {
		z = z.Contiguous()
	}
	return z.Storage(), z.Offset(), z.Strides()[0]
}

// StudentGradient applies the upstream scale before narrowing once.
func StudentGradient[T float32 | float64](dst []T, student, teacher []float64, scale float64) {
	for j, v := range student {
		dst[j] = T(scale * (v - teacher[j]))
	}
}
