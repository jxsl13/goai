//go:build goexperiment.simd && (amd64 || arm64) && !(darwin && arm64 && cgo)

package cpu

import (
	"math"
	"simd/archsimd"

	"github.com/jxsl13/goai/tensor"
)

// matmulRightTransposedSIMDF32 reads contiguous checkpoint rows. It transposes
// four weights at a time in registers so every output keeps its ascending
// float32 FMA chain, as in the dense SIMD kernel. Short ARM batches
// can reuse a packed panel across rows.
func matmulRightTransposedSIMDF32(a, b, out *tensor.Tensor, m, k, n int) bool {
	if !shortProjectionSIMD() || m > 32 || k < 32 || n < 32 || k%4 != 0 || n%8 != 0 ||
		a.Strides()[1] != 1 || a.Strides()[0] < k || b.Strides()[0] != 1 || b.Strides()[1] < k {
		return false
	}
	x, weights, dst := a.Storage().F32()[a.Offset():], b.Storage().F32()[b.Offset():], out.Storage().F32()
	lda, ldb := a.Strides()[0], b.Strides()[1]
	if m <= 2 {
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
	} else if !matmulBatchedCheckpointF32(x, weights, dst, m, k, n, lda, ldb) {
		return false
	}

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
		a, b, c, d := transposeCheckpointQuadF32(w0[p:], w1[p:], w2[p:], w3[p:])
		sum = archsimd.BroadcastFloat32x4(row[p]).MulAdd(a, sum)
		sum = archsimd.BroadcastFloat32x4(row[p+1]).MulAdd(b, sum)
		sum = archsimd.BroadcastFloat32x4(row[p+2]).MulAdd(c, sum)
		sum = archsimd.BroadcastFloat32x4(row[p+3]).MulAdd(d, sum)
	}
	return sum
}

// transposeCheckpointQuadF32 returns four consecutive input features, each
// with one lane per output column.
func transposeCheckpointQuadF32(w0, w1, w2, w3 []float32) (archsimd.Float32x4, archsimd.Float32x4, archsimd.Float32x4, archsimd.Float32x4) {
	a, b := checkpointBits(archsimd.LoadFloat32x4(w0)), checkpointBits(archsimd.LoadFloat32x4(w1))
	c, d := checkpointBits(archsimd.LoadFloat32x4(w2)), checkpointBits(archsimd.LoadFloat32x4(w3))
	lo0, lo1 := a.InterleaveLo(c), b.InterleaveLo(d)
	hi0, hi1 := a.InterleaveHi(c), b.InterleaveHi(d)
	return checkpointFloat(lo0.InterleaveLo(lo1)), checkpointFloat(lo0.InterleaveHi(lo1)),
		checkpointFloat(hi0.InterleaveLo(hi1)), checkpointFloat(hi0.InterleaveHi(hi1))
}
