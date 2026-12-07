package cpu

import "github.com/jxsl13/goai/tensor"

//go:noescape
func gemmDenseNarrow2F32NEON(a, b, out *float32, rows, features int)

//go:noescape
func gemmDenseNarrow4F32NEON(a, b, out *float32, rows, features int)

//go:noescape
func gemmDenseNarrow2F64NEON(a, b, out *float64, rows, features int)

//go:noescape
func gemmDenseNarrow4F64NEON(a, b, out *float64, rows, features int)

func matmulDenseNarrow(a, b, out *tensor.Tensor, m, k, n int) bool {
	// Full tiles amortize setup while keeping the existing paths for
	// strided inputs, odd reductions and short products.
	if m < 16 || m%4 != 0 || k < 32 || k%2 != 0 || !a.IsContiguous() || !b.IsContiguous() {
		return false
	}
	switch a.Dtype() {
	case tensor.F32:
		if f32NativeKernels {
			return false
		}
		x := a.Storage().F32()[a.Offset():]
		w := b.Storage().F32()[b.Offset():]
		dst := out.Storage().F32()[:m*n]
		run := gemmDenseNarrow2F32NEON
		if n == 4 {
			run = gemmDenseNarrow4F32NEON
		}
		parallelWork(m/4, 4*k*n, func(lo, hi int) {
			run(&x[lo*4*k], &w[0], &dst[lo*4*n], (hi-lo)*4, k)
		})
		for _, value := range dst {
			if value != value {
				return false
			}
		}
	case tensor.F64:
		x := a.Storage().F64()[a.Offset():]
		w := b.Storage().F64()[b.Offset():]
		dst := out.Storage().F64()[:m*n]
		run := gemmDenseNarrow2F64NEON
		if n == 4 {
			run = gemmDenseNarrow4F64NEON
		}
		parallelWork(m/4, 4*k*n, func(lo, hi int) {
			run(&x[lo*4*k], &w[0], &dst[lo*4*n], (hi-lo)*4, k)
		})
		for _, value := range dst {
			if value != value {
				// The scalar fallback accumulates into the destination.
				clear(dst)
				return false
			}
		}
	default:
		return false
	}
	return true
}
