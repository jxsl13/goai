package cpu

import (
	"runtime"

	"github.com/jxsl13/goai/tensor"
)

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

// checkpointNarrowF32 computes the transposed product W·Xᵀ with the dense
// narrow kernel. Only the two or four activation rows need packing; the
// checkpoint rows are already contiguous. dst receives the result as X·Wᵀ.
func checkpointNarrowF32(x, weights, dst []float32, m, k, n, lda, ldb int) bool {
	// On the M2 Pro the portable four-row tiles are faster for narrower
	// projections at high worker counts. Keep those shapes on that path.
	if runtime.GOOS != "darwin" || (m != 2 && (m != 4 || n < 1024)) ||
		n < 32 || n%4 != 0 || k < 32 || k%2 != 0 || ldb != k {
		return false
	}
	buf := getF32Raw(m * k)
	defer putF32(buf)
	packed := *buf
	dot := gemmDenseNarrow2F32NEON
	if m == 2 {
		for j := range k {
			packed[2*j], packed[2*j+1] = x[j], x[lda+j]
		}
	} else {
		dot = gemmDenseNarrow4F32NEON
		for j := range k {
			v := packed[4*j:][:4]
			v[0], v[1], v[2], v[3] = x[j], x[lda+j], x[2*lda+j], x[3*lda+j]
		}
	}
	parallelWork(n/4, 4*k*m, func(lo, hi int) {
		const tileCols = 64
		var tile [4 * tileCols]float32
		for col, end := lo*4, hi*4; col < end; {
			width := min(tileCols, end-col)
			dot(&weights[col*k], &packed[0], &tile[0], width, k)
			for i := range m {
				row := dst[i*n+col:][:width]
				for j := range row {
					row[j] = tile[j*m+i]
				}
			}
			col += width
		}
	})
	return true
}
