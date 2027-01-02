//go:build !arm64

package autograd

import "github.com/jxsl13/goai/tensor"

func supportsChannelProduct(tensor.Dtype, int) bool { return false }
func productSum(dst, g, x *tensor.Tensor) bool      { return false }
