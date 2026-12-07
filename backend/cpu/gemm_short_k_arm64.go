package cpu

import "github.com/jxsl13/goai/tensor"

//go:noescape
func gemmShortKF32NEON(a, b, dst *float32, rows, n, k int)

//go:noescape
func gemmShortKF64NEON(a, b, dst *float64, rows, n, k int)

//go:noescape
func gemmShortKF32Rows4NEON(a, b, dst *float32, rows, n, k int)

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
		runShortKF32Rows(x, w, c, m, n, k)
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

func runShortKF32Rows(a, b, out []float32, m, n, k int) {
	const tile = 4
	parallelWork((m+tile-1)/tile, tile*k*n, func(lo, hi int) {
		start, end := lo*tile, min(hi*tile, m)
		prefix := (end - start) &^ (tile - 1)
		if prefix != 0 {
			gemmShortKF32Rows4NEON(&a[start*k], &b[0], &out[start*n], prefix, n, k)
		}
		if start += prefix; start < end {
			gemmShortKF32NEON(&a[start*k], &b[0], &out[start*n], end-start, n, k)
		}
	})
}
