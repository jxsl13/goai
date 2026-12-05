//go:build goexperiment.simd && (amd64 || arm64) && !(darwin && arm64 && cgo)

package cpu

import (
	"math"
	"simd/archsimd"

	"github.com/jxsl13/goai/tensor"
)

// matmulRightTransposedSIMDF32 reads contiguous checkpoint rows. It transposes
// four weights at a time in registers so every output keeps its ascending
// float32 FMA chain, as in the dense SIMD kernel.
func matmulRightTransposedSIMDF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	if !shortProjectionSIMD() || m > 2 || k < 32 || n < 32 || k%4 != 0 || n%8 != 0 ||
		a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	const columns = 32
	parallelWork(1+(n-1)/columns, m*k*columns, func(lo, hi int) {
		for i := range m {
			row, output := x[i*lda:][:k], dst[i*n:][:n]
			for j, end := lo*columns, min(hi*columns, n); j < end; j += 4 {
				dot4CheckpointF32(row, weights[j*ldb:][:k], weights[(j+1)*ldb:][:k],
					weights[(j+2)*ldb:][:k], weights[(j+3)*ldb:][:k]).Store(output[j:])
			}
		}
	})
	for _, v := range dst[:m*n] {
		if math.IsNaN(float64(v)) {
			return false
		}
	}
	return true
}

func dot4CheckpointF32(row, w0, w1, w2, w3 []float32) archsimd.Float32x4 {
	var sum archsimd.Float32x4
	for p := 0; p < len(row); p += 4 {
		a, b := checkpointBits(archsimd.LoadFloat32x4(w0[p:])), checkpointBits(archsimd.LoadFloat32x4(w1[p:]))
		c, d := checkpointBits(archsimd.LoadFloat32x4(w2[p:])), checkpointBits(archsimd.LoadFloat32x4(w3[p:]))
		lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(d)
		hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(d)
		sum = archsimd.BroadcastFloat32x4(row[p]).MulAdd(checkpointFloat(lo0.InterleaveLo(lo1)), sum)
		sum = archsimd.BroadcastFloat32x4(row[p+1]).MulAdd(checkpointFloat(lo0.InterleaveHi(lo1)), sum)
		sum = archsimd.BroadcastFloat32x4(row[p+2]).MulAdd(checkpointFloat(hi0.InterleaveLo(hi1)), sum)
		sum = archsimd.BroadcastFloat32x4(row[p+3]).MulAdd(checkpointFloat(hi0.InterleaveHi(hi1)), sum)
	}
	return sum
}
