package gguf

import (
	"math"

	"github.com/jxsl13/goai/tensor"
)

var decodeRowsNative func(*tensor.Tensor, []byte, QuantType, int, int, int, int) (*tensor.Tensor, bool)

// QMatMulDecodeRows projects contiguous CPU F32 rows using the same
// reduction order as separate single-row QMatMul calls. The ARM64 kernel
// accepts two to 32 rows and Q8_0, Q4_K, Q5_K or Q6_K weights shaped [n,k].
// It returns nil, false for unsupported inputs or nonfinite results.
// Callers can then fall back to their normal single-row path.
func QMatMulDecodeRows(x *tensor.Tensor, weight []byte, qt QuantType, n, k int) (*tensor.Tensor, bool) {
	if decodeRowsNative == nil || x == nil || x.Ndim() != 2 || x.Dtype() != tensor.F32 ||
		!x.IsContiguous() || x.Device().Kind() != tensor.KindCPU || x.Shape()[1] != k {
		return nil, false
	}
	m := x.Shape()[0]
	if m < 2 || m > 32 || k <= 0 || k%blockElems != 0 || n <= 0 || n > math.MaxInt/4/m || k > math.MaxInt/4/m {
		return nil, false
	}
	if qt != Q8_0 && (k%qkK != 0 || qt != Q4_K && qt != Q5_K && qt != Q6_K) {
		return nil, false
	}
	rb, err := byteSize(uint32(qt), k)
	if err != nil || rb <= 0 || len(weight)%rb != 0 || len(weight)/rb != n {
		return nil, false
	}
	return decodeRowsNative(x, weight, qt, m, n, k, rb)
}
