//go:build !darwin || !arm64

package autograd

import "github.com/jxsl13/goai/tensor"

func halfSumPrefix([]uint16, []uint16, tensor.Dtype) int { return 0 }
