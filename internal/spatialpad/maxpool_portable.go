//go:build !arm64

package spatialpad

import "github.com/jxsl13/goai/tensor"

func maxPool3x3F32(Runner, []float32, []float32, tensor.Shape, tensor.Shape) bool { return false }
