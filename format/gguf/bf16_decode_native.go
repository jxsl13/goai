//go:build arm64 || amd64

package gguf

import (
	"math"
	"sync/atomic"
)

// A half-full tail can overlap an earlier tile in this worker's range.
// Recomputed columns have exactly the same dot order.
func bf16TileStart(j, lo, hi, columns int) (int, bool) {
	if hi-j >= columns {
		return j, true
	}
	return hi - columns, hi-j >= columns/2 && hi-lo >= columns
}

func bf16DecodeNative(input []float32, weights []byte, output []float32) bool {
	if bf16DecodeGather(input, weights, output) {
		return true
	}
	if bf16DecodeAVX2(input, weights, output, 1) {
		return true
	}
	const columns = nativeBF16DecodeColumns
	k, n := len(input), len(output)
	if !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, k, columns, func(lo, hi int) {
		j := lo
		for ; j < hi; j += columns {
			start, ok := bf16TileStart(j, lo, hi, columns)
			if !ok {
				break
			}
			directBF16F64Tile1(&input[0], &weights[start*rowBytes], &output[start], k)
			for col := start; col < start+columns; col++ {
				if math.IsNaN(float64(output[col])) {
					output[col] = float32(dotBF16Row(input, weights[col*rowBytes:][:rowBytes]))
				}
			}
		}
		for ; j < hi; j++ {
			output[j] = float32(dotBF16Row(input, weights[j*rowBytes:][:rowBytes]))
		}
	})
	return true
}

func bf16DecodeFourNative(input []float32, weights []byte, output []float32) bool {
	if bf16DecodeAVX2(input, weights, output, 4) {
		return true
	}
	const columns = 4
	k, n := len(input)/4, len(output)/4
	if !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	rowBytes := 2 * k
	first, second := input[:k], input[k:][:k]
	third, fourth := input[2*k:][:k], input[3*k:]
	fallback := func(j int) {
		a, b, c, d := dotBF16Four(first, second, third, fourth, weights[j*rowBytes:][:rowBytes])
		output[j], output[n+j], output[2*n+j], output[3*n+j] = float32(a), float32(b), float32(c), float32(d)
	}
	qmatmulParallelChunksAligned(n, 4*k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			directBF16F64Tile4x4(&input[0], &weights[j*rowBytes], &output[j], k, n)
			for col := j; col < j+columns; col++ {
				if math.IsNaN(float64(output[col])) || math.IsNaN(float64(output[n+col])) ||
					math.IsNaN(float64(output[2*n+col])) || math.IsNaN(float64(output[3*n+col])) {
					fallback(col)
				}
			}
		}
		for ; j < hi; j++ {
			fallback(j)
		}
	})
	return true
}

func bf16DecodeMixedNative(input []float32, weights []byte, output []float32, m, n, k int) bool {
	columns := nativeBF16MixedColumns(m)
	if columns == 0 || !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	var needsScalar atomic.Bool
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		col := lo
		for ; col+columns <= hi; col += columns {
			directBF16MixedTile(input, weights[col*rowBytes:], output[col:], m, n, k, columns)
		}

		for j := col; j < hi; j++ {
			weightRow := weights[j*rowBytes:][:rowBytes]
			for row := range m {
				activation := input[row*k : (row+1)*k]
				output[row*n+j] = float32(dotBF16Row(activation, weightRow))
			}
		}

		// Nonfinite outputs use the existing general path for its exact NaN bits.
		for row := range m {
			for _, value := range output[row*n+lo : row*n+hi] {
				if math.IsNaN(float64(value)) {
					needsScalar.Store(true)
					return
				}
			}
		}
	})
	return !needsScalar.Load()
}
