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
	if x == nil || x.Ndim() != 2 {
		return nil, backend.ErrQuantUnsupported
	}
	m := x.Shape()[0]
	if m == 1 {
		if qt != gguf.Q5_0 || !bf16amx.EligibleQ50Direct(n, k) {
			return nil, backend.ErrQuantUnsupported
		}
	} else if m < bf16amx.MinKQuantRows && !bf16amx.EligibleQuant(m, n, k) {
		return nil, backend.ErrQuantUnsupported
	}
	switch qt {
	case gguf.Q8_0:
		if m < bf16amx.MinKQuantRows || n%32 != 0 || !bf16amx.EligibleQuant(m, n, k) {
			return nil, backend.ErrQuantUnsupported
		}
		return gguf.QMatMulF32(x, weight, qt, n, k)
	case gguf.Q4_K, gguf.Q6_K, gguf.Q5_0:
		return gguf.QMatMulF32(x, weight, qt, n, k)
	default:
		return nil, backend.ErrQuantUnsupported
	}
}
