//go:build !arm64

package cpu

import "github.com/jxsl13/goai/tensor"

func matmulDenseNarrow(_, _, _ *tensor.Tensor, _, _, _ int) bool {
	return false
}
