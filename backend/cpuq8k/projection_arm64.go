//go:build cgo && (darwin || linux)

package cpuq8k

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// QMatMul projects a single input using the ARM64 GGUF decode order.
func (p provider) QMatMul(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 {
		return nil, backend.ErrQuantUnsupported
	}
	return p.projectExact(x, weight, qt, n, k)
}

// QMatMulStrictBatch shares weight decoding across input rows while
// retaining the accumulation order of QMatMul for each result.
func (p provider) QMatMulStrictBatch(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] < 2 || x.Shape()[0] > shortI8MMPrefillRows {
		return nil, backend.ErrQuantUnsupported
	}
	return p.projectExact(x, weight, qt, n, k)
}

func (p provider) projectExact(x *tensor.Tensor, weight []byte, qt uint32, n, k int) (*tensor.Tensor, error) {
	if x.Dtype() != tensor.F32 || x.Device().Kind() != tensor.KindCPU || n == 0 || k == 0 {
		return nil, backend.ErrQuantUnsupported
	}
	switch gguf.QuantType(qt) {
	case gguf.IQ4_XS:
		return iqBatch(x, weight, n, k)
	case gguf.Q5_K:
		return p.q5Project(x, weight, n, k)
	case gguf.Q8_0:
		return p.q8Project(x, weight, n, k)
	default:
		return nil, backend.ErrQuantUnsupported
	}
}
