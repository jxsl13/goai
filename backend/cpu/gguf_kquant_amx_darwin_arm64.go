//go:build goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/tensor"
)

func (*Backend) QMatMul(x *tensor.Tensor, weight []byte, code uint32, n, k int) (*tensor.Tensor, error) {
	qt := gguf.QuantType(code)
	if x == nil || x.Ndim() != 2 || x.Shape()[0] < bf16amx.MinKQuantRows || (qt != gguf.Q4_K && qt != gguf.Q6_K) {
		return nil, backend.ErrQuantUnsupported
	}
	return gguf.QMatMulF32(x, weight, qt, n, k)
}
