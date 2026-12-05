//go:build goexperiment.simd && !(darwin && arm64 && cgo)

package cpu

import "simd/archsimd"

func shortProjectionSIMD() bool { return gemmHasFMA }

func checkpointBits(x archsimd.Float32x4) archsimd.Uint32x4 { return x.AsUint32x4() }

func checkpointFloat(x archsimd.Uint32x4) archsimd.Float32x4 { return x.AsFloat32x4() }

func matmulBatchedCheckpointF32(x, weights, dst []float32, m, k, n, lda, ldb int) bool {
	return false
}
