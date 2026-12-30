//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/hostmatmul"
	"github.com/jxsl13/goai/tensor"
)

// QKVMatMul computes three ordered Float32 or Float64 products with a shared
// left operand on supported M2 systems. The caller records the MatMul nodes.
func (b *Backend) QKVMatMul(ctx *backend.Context, x *tensor.Tensor, weights [3]*tensor.Tensor) ([3]*tensor.Tensor, bool) {
	var out [3]*tensor.Tensor
	if !bf16amx.Available() || b != std || ctx == nil || x == nil || ctx.HasOpBackendOverrides() ||
		x.Ndim() != 2 || x.Device().Kind() != tensor.KindCPU {
		return out, false
	}
	dtype := x.Dtype()
	if dtype != tensor.F32 && dtype != tensor.F64 {
		return out, false
	}
	if ctx.Backend != b {
		switch scope := ctx.Backend.(type) {
		case *gptAttentionF64Backend:
			if dtype != tensor.F64 || scope == nil || scope.Backend != b {
				return out, false
			}
		case *gptAdamWWorkspaceBackend:
			if dtype != tensor.F32 || scope == nil || scope.Backend != b {
				return out, false
			}
		default:
			return out, false
		}
	}
	m, k := x.Shape()[0], x.Shape()[1]
	if m < 64 || m%16 != 0 || k < 128 || k%32 != 0 {
		return out, false
	}
	lda, ta, ok := hostmatmul.BLASLayout(x)
	if !ok {
		return out, false
	}
	var stride [3]int
	var transposed [3]bool
	for i, w := range weights {
		if w == nil || w.Ndim() != 2 || w.Dtype() != dtype || w.Device().Kind() != tensor.KindCPU ||
			w.Shape()[0] != k || w.Shape()[1] != k {
			return out, false
		}
		stride[i], transposed[i], ok = hostmatmul.BLASLayout(w)
		if !ok {
			return out, false
		}
	}
	for i := range out {
		out[i] = tensor.NewOn(ctx.Device(), dtype, tensor.Shape{m, k})
	}
	if dtype == tensor.F32 {
		var products [3]amxProjection[float32]
		for i, w := range weights {
			products[i] = amxProjection[float32]{
				weight: w.Storage().F32()[w.Offset():], out: out[i].Storage().F32(),
				stride: stride[i], featureMajor: !transposed[i],
			}
		}
		if !runWidenedF32AMX(x.Storage().F32()[x.Offset():], lda, ta, m, k, k, products[:]) {
			return [3]*tensor.Tensor{}, false
		}
	} else {
		var products [3]amxProjection[float64]
		for i, w := range weights {
			products[i] = amxProjection[float64]{
				weight: w.Storage().F64()[w.Offset():], out: out[i].Storage().F64(),
				stride: stride[i], featureMajor: !transposed[i],
			}
		}
		runF64AMX(x.Storage().F64()[x.Offset():], lda, ta, m, k, k, products[:])
		for _, product := range products {
			for _, value := range product.out {
				if value != value {
					return [3]*tensor.Tensor{}, false
				}
			}
		}
	}
	return out, true
}
