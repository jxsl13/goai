package gguf

import (
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func init() { decodeRowsNative = decodeRowsARM64 }

func decodeRowsARM64(x *tensor.Tensor, weight []byte, qt QuantType, m, n, k, rb int) (*tensor.Tensor, bool) {
	decode := quantRowDecoder(qt)
	order := &linearOrder[0]
	if qt == Q6_K {
		order = &q6Order[0]
	}
	src := x.Storage().F32()[x.Offset():][:m*k]
	result := tensor.New(tensor.F32, tensor.Shape{m, n})
	dst := result.Storage().F32()
	qmatmulParallelChunks(n, m*k, func(lo, hi int) {
		row, holder := borrowQuantScratch(k)
		defer releaseQuantScratch(holder)
		for col := lo; col < hi; col++ {
			decode(row, weight[col*rb:][:rb])
			for r := 0; r < m; r += 4 {
				var sums [4]float32
				// Repeat the final valid input to fill a partial tile.
				dotStrict4(&src[r*k], &src[min(r+1, m-1)*k],
					&src[min(r+2, m-1)*k], &src[min(r+3, m-1)*k],
					&row[0], order, &sums[0], k/qkK)
				for j := range min(4, m-r) {
					dst[(r+j)*n+col] = sums[j]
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
func dotStrict4(a, b, c, d, w *float32, order *byte, out *float32, blocks int)
