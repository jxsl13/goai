//go:build !arm64

package autograd

import "github.com/jxsl13/goai/tensor"

func nativeBroadcastSum(dst, src *tensor.Tensor) bool { return false }
