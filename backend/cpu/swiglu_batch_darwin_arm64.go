//go:build !goexperiment.simd

package cpu

import nativeParallel "github.com/jxsl13/goai/internal/parallel"

func fuseSwiGLUBatch(gate, up []float32) bool {
	const chunk = 4096
	n := len(gate)
	if n < 2*chunk || n%4 != 0 || len(up) != n {
		return false
	}
	nativeParallel.Rows(1+(n-1)/chunk, func(lo, hi int) {
		start, end := lo*chunk, min(hi*chunk, n)
		if !fuseSwiGLUFourLanes(&gate[start], &up[start], end-start) {
			fuseSwiGLUF32(gate[start:end], up[start:end])
		}
	})
	return true
}

// fuseSwiGLUFourLanes processes n elements, which must be a multiple of four.
// A gate outside [-600, 600] or a NaN rejects the whole range before any write.
//
//go:noescape
func fuseSwiGLUFourLanes(gate, up *float32, n int) bool
