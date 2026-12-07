package cpu

import "github.com/jxsl13/goai/tensor"

//go:noescape
func gemmShortKF32NEON(a, b, dst *float32, rows, n, k int)

//go:noescape
func gemmShortKF64NEON(a, b, dst *float64, rows, n, k int)

func matmulShortTransposedRight(a, b, out *tensor.Tensor, m, k, n int) bool {
	if m < 16 || n < 64 || n%4 != 0 || !a.IsContiguous() ||
		b.Strides()[0] != 1 || b.Strides()[1] != k {
		return false
	}
	switch a.Dtype() {
	case tensor.F32:
		if f32NativeKernels {
			return false
		}
		x := a.Storage().F32()[a.Offset():][:m*k]
		w := b.Storage().F32()[b.Offset():][:n*k]
		if !mhaFiniteInputs(x, w) {
			return false
		}
		c := out.Storage().F32()
		parallelWork(m, k*n, func(lo, hi int) {
			gemmShortKF32NEON(&x[lo*k], &w[0], &c[lo*n], hi-lo, n, k)
		})
	case tensor.F64:
		x := a.Storage().F64()[a.Offset():][:m*k]
		w := b.Storage().F64()[b.Offset():][:n*k]
		if !mhaBoundedF64Inputs(x, w) {
			return false
		}
		c := out.Storage().F64()
		parallelWork(m, k*n, func(lo, hi int) {
			gemmShortKF64NEON(&x[lo*k], &w[0], &c[lo*n], hi-lo, n, k)
		})
	default:
		return false
	}
	return true
}
