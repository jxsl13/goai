//go:build goexperiment.simd

package gguf

import (
	"github.com/jxsl13/goai/internal/bf16amx"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/simd"
)

func quantDecodeAMXF32(input, output []float32, m, n, k int, decode func([]float32, int)) bool {
	return bf16amx.DequantizedF32(input, output, m, n, k, qmatmulParallelChunks, decode)
}

func quantDecodeQ50F32(x []float32, weight []byte, out []float32, m, n, k, rowBytes int) bool {
	// A second pass over the weight row costs more than packing it once.
	// Keep segmented accumulation for wide projections.
	if m > 4 || k > 8192 {
		return quantDecodeAMXF32(x, out, m, n, k, func(dst []float32, col int) {
			dequantQ5_0Into(dst, weight[col*rowBytes:][:rowBytes])
		})
	}
	if !bf16amx.EligibleQ50Direct(n, k) {
		return false
	}
	scales := half.F16TableBase()
	qmatmulParallelChunks(n, m*k, func(lo, hi int) {
		var dst [4]float32
		for i := lo; i < hi; i++ {
			q50ShortNeon(&x[0], &weight[i*rowBytes], scales, &qKByteToF32Indexes[0], &q50Masks[0], k/blockElems, m, &dst[0])
			for j := range m {
				out[j*n+i] = dst[j]
			}
		}
	})
	return simd.AllFiniteF32(out)
}
