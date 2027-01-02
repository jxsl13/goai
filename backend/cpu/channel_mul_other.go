//go:build !arm64

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func mulF32(dst, a, b []float32)                                                       { simd.MulF32(dst, a, b) }
func mulF64(dst, a, b []float64)                                                       { simd.MulF64(dst, a, b) }
func channelRows(backend.Op, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor, int) bool { return false }
