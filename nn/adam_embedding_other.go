//go:build !arm64

package nn

import "github.com/jxsl13/goai/tensor"

func adamCanSkip(*tensor.Tensor, *tensor.Tensor, []bool, *adamF64Coefficients) bool { return false }
func adamDispatch(p, g *tensor.Tensor, active []bool, decay float64, update func(int, int)) {
	parStep(p.Numel(), update)
}
