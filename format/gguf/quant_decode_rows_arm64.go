package gguf

import (
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func init() { decodeRowsNative = decodeRowsARM64 }

func decodeRowsARM64(x *tensor.Tensor, weight []byte, qt QuantType, m, n, k, rb int) (*tensor.Tensor, bool) {
	if qt == Q8_0 {
		return decodeQ8Rows(x, weight, m, n, k, rb)
	}
	decode := quantRowDecoder(qt)
	order := &linearOrder[0]
	if qt == Q6_K {
		order = &q6Order[0]
	}
	src := x.Storage().F32()[x.Offset():][:m*k]
	result := tensor.NewOn(x.Device(), tensor.F32, tensor.Shape{m, n})
	dst := result.Storage().F32()
	qmatmulParallelChunksAligned(n, m*k, 2, func(lo, hi int) {
		buf, holder := borrowQuantScratch(2 * k)
		defer releaseQuantScratch(holder)
		for col := lo; col < hi; col += 2 {
			decode(buf[:k:k], weight[col*rb:][:rb])
			// Duplicate only the pointer for an odd tail and store valid cells.
			w1 := &buf[0]
			if col+1 < hi {
				decode(buf[k:], weight[(col+1)*rb:][:rb])
				w1 = &buf[k]
			}
			for r := 0; r < m; r += 2 {
				var sums [4]float32
				dotDecode2x2(&src[r*k], &src[min(r+1, m-1)*k], &buf[0], w1, order, &sums[0], k/qkK)
				dst[r*n+col] = sums[0]
				if col+1 < hi {
					dst[r*n+col+1] = sums[1]
				}
				if r+1 < m {
					dst[(r+1)*n+col] = sums[2]
					if col+1 < hi {
						dst[(r+1)*n+col+1] = sums[3]
					}
				}
			}
		}
	})
	if !simd.AllFiniteF32(dst) {
		return nil, false
	}
	return result, true
}

// Each entry indexes a band of 16 features inside one superblock.
// Q6_K consumes the even bands before the odd bands in each half.
var linearOrder = [16]byte{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
var q6Order = [16]byte{0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15}

//go:noescape
func dotDecode2x2(x0, x1, w0, w1 *float32, order *byte, out *float32, blocks int)

func decodeQ8Rows(x *tensor.Tensor, weight []byte, m, n, k, rb int) (*tensor.Tensor, bool) {
	// Share each worker dispatch across prompt rows, retaining the
	// single-row NEON order even for two inputs.
	src := x.Storage().F32()[x.Offset():][:m*k]
	result := tensor.NewOn(x.Device(), tensor.F32, tensor.Shape{m, n})
	dst := result.Storage().F32()
	qmatmulParallelChunks(n, m*k, func(lo, hi int) {
		decodeQ8Range(src, weight, dst, m, n, k, rb, lo, hi)
	})
	if !simd.AllFiniteF32(dst) {
		return nil, false
	}
	return result, true
}

// dotQ8TileNeon reads count rows (2 to 4) and writes four sums.
// The stride is in bytes. Ignore sums beyond count.
//
//go:noescape
func dotQ8TileNeon(x *float32, raw *byte, scales *float32, indexes *byte, blocks, stride, count int, dst *float32)

func decodeQ8Range(src []float32, weight []byte, dst []float32, m, n, k, rb, lo, hi int) {
	row := 0
	for ; row+2 <= m; row += 4 {
		count := min(4, m-row)
		var sums [4]float32
		for col := lo; col < hi; col++ {
			dotQ8TileNeon(&src[row*k], &weight[col*rb], half.F16TableBase(), &qKByteToF32Indexes[0], k/blockElems, k*4, count, &sums[0])
			for i, v := range sums[:count] {
				dst[(row+i)*n+col] = v
			}
		}
	}
	for ; row < m; row++ {
		q8FusedDecodeM1Neon(src[row*k:][:k], weight[lo*rb:], hi-lo, k, rb, dst[row*n+lo:row*n+hi])
	}
}
