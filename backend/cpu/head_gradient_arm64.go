//go:build !goexperiment.simd

package cpu

import (
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// shortHeadGradient computes Xᵀ dY directly from the two training matrices.
// For a few supervised rows the register tile avoids both a transpose copy
// and an output-sized FP64 scratch buffer. Longer reductions favor packing,
// especially for tall (tied) vocabulary gradients.
func shortHeadGradient(a, b, out *tensor.Tensor, m, k, n int) bool {
	// Xᵀ dY for the first adapter matrix also fits this tile exactly.
	adapter := (n == 8 || n == 16) && k >= 8 && k <= 4096 && m*k*n >= 1<<15
	head := k >= 1 && k <= 12 && (k <= 8 || n >= 4096) && n >= 64 && m*n >= 1<<16
	if (!adapter && !head) || m < 32 || m%4 != 0 || n%8 != 0 ||
		a.Strides()[0] != 1 || a.Strides()[1] < m || b.Strides()[1] != 1 || b.Strides()[0] < n {
		return false
	}
	lda, ldb := a.Strides()[1], b.Strides()[0]
	x := a.Storage().F32()[a.Offset():][:(k-1)*lda+m]
	y := b.Storage().F32()[b.Offset():][:(k-1)*ldb+n]
	z := out.Storage().F32()[:m*n]
	// Preserve NaN payload selection on the original path. Padding can
	// belong to a different view, so only read elements of these tensors.
	for p := range k {
		if !simd.AllFiniteF32(x[p*lda:][:m]) || !simd.AllFiniteF32(y[p*ldb:][:n]) {
			return false
		}
	}
	parallelWork(m/4, 4*k*n, func(lo, hi int) {
		headGradientRows(&x[lo*4], &y[0], &z[lo*4*n], hi-lo, k, n, lda, ldb)
	})
	return true
}

//go:noescape
func headGradientRows(x, y, z *float32, groups, k, n, lda, ldb int)
