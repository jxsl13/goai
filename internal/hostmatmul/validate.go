// Package hostmatmul validates matrix products for host CPU backends.
package hostmatmul

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// Dimensions returns M, K and N for A[M,K] times B[K,N].
func Dimensions(name string, in []*tensor.Tensor) (m, k, n int, err error) {
	if len(in) != 2 {
		return 0, 0, 0, fmt.Errorf("%s: matmul wants 2 inputs, got %d", name, len(in))
	}
	a, b := in[0], in[1]
	if a.Ndim() != 2 || b.Ndim() != 2 {
		return 0, 0, 0, fmt.Errorf("%s: matmul needs rank-2, got %dD and %dD", name, a.Ndim(), b.Ndim())
	}
	if a.Dtype() != b.Dtype() {
		return 0, 0, 0, fmt.Errorf("%s: matmul dtype mismatch %v vs %v", name, a.Dtype(), b.Dtype())
	}
	m, k = a.Shape()[0], a.Shape()[1]
	k2, n := b.Shape()[0], b.Shape()[1]
	if k != k2 {
		return 0, 0, 0, fmt.Errorf("%s: matmul inner dim mismatch %v · %v", name, a.Shape(), b.Shape())
	}
	return m, k, n, nil
}

// Destination checks caller-owned CPU output storage, including aliasing.
func Destination(name string, in, outputs []*tensor.Tensor, m, n int) (*tensor.Tensor, error) {
	if len(outputs) != 1 {
		return nil, fmt.Errorf("%s: matmul into wants 1 output, got %d", name, len(outputs))
	}
	out := outputs[0]
	if out == nil {
		return nil, fmt.Errorf("%s: matmul into output is nil", name)
	}
	if out.Dtype() != in[0].Dtype() || !out.Shape().Equal(tensor.Shape{m, n}) {
		return nil, fmt.Errorf("%s: matmul into output %v/%v, want [%d %d]/%v", name,
			out.Shape(), out.Dtype(), m, n, in[0].Dtype())
	}
	if !out.IsContiguous() || out.Offset() != 0 {
		return nil, fmt.Errorf("%s: matmul into output must be dense and offset-zero", name)
	}
	if out.Device().Kind() != tensor.KindCPU {
		return nil, fmt.Errorf("%s: matmul into output must be on cpu, got %v", name, out.Device().Kind())
	}
	for _, x := range in {
		if out.Storage() == x.Storage() || (out.Dtype() == tensor.F32 && strided.OverlapF32(out.Storage().F32(), x.Storage().F32())) {
			return nil, fmt.Errorf("%s: matmul into output must not alias an input", name)
		}
	}
	return out, nil
}

// BLASLayout reports the row stride and transpose flag of a matrix that
// BLAS can address from its first logical element without gathering.
func BLASLayout(t *tensor.Tensor) (stride int, transposed, ok bool) {
	rows, cols := t.Shape()[0], t.Shape()[1]
	s := t.Strides()
	if s[1] == 1 && s[0] >= cols && s[0] <= math.MaxInt32 {
		return s[0], false, true
	}
	if s[0] == 1 && s[1] >= rows && s[1] <= math.MaxInt32 {
		return s[1], true, true
	}
	return 0, false, false
}
