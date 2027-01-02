//go:build goexperiment.simd

package nn

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func init() { tryCPUQ8Group = cpuQ8Group }

func cpuQ8Group(ctx *backend.Context, x *tensor.Tensor, b backend.Backend, weights []*QuantLinear) ([3]*tensor.Tensor, bool) {
	var empty [3]*tensor.Tensor
	if ctx == nil || ctx.Backend == nil || ctx.Recorder != nil || ctx.HasOpBackendOverrides() || len(weights) < 2 || len(weights) > len(empty) {
		return empty, false
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok || cpu != ctx.Backend || b != nil && b != cpu {
		return empty, false
	}
	var raw [3]gguf.QuantTensor
	var dims [3][2]int
	for i, w := range weights {
		if w == nil || w.QT != gguf.Q8_0 {
			return empty, false
		}
		dims[i] = [2]int{w.Out, w.In}
		raw[i] = gguf.QuantTensor{Data: w.Weight, GGType: uint32(w.QT), Shape: dims[i][:]}
	}
	return gguf.QMatMulF32Group(x, raw[:len(weights)])
}
