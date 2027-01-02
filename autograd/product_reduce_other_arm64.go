//go:build !darwin

package autograd

import "github.com/jxsl13/goai/tensor"

func supportsHalfProduct(tensor.Dtype) bool                                      { return false }
func productRowsHalf(dst, g, x *uint16, rows, cols, n int, dt tensor.Dtype) bool { return false }
