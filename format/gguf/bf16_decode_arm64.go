package gguf

import (
	"math"
	"sync/atomic"
)

const nativeBF16DecodeColumns = 8

// directBF16F64Tile1 loads four features at a time from eight checkpoint
// rows and accumulates each output in float64 in ascending feature order.
//
//go:noescape
func directBF16F64Tile1(x *float32, weights *byte, dst *float32, k int)

// directBF16F64Tile2x8 shares each weight conversion across two activation rows.
//
//go:noescape
func directBF16F64Tile2x8(x *float32, weights *byte, dst *float32, k, ldc int)

func bf16DecodePairNative(input []float32, weights []byte, output []float32) bool {
	const columns = 8
	k, n := len(input)/2, len(output)/2
	if !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	rowBytes := 2 * k
	first, second := input[:k], input[k:]
	qmatmulParallelChunksAligned(n, 2*k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			directBF16F64Tile2x8(&input[0], &weights[j*rowBytes], &output[j], k, n)
			for col := j; col < j+columns; col++ {
				if math.IsNaN(float64(output[col])) || math.IsNaN(float64(output[n+col])) {
					a, b := dotBF16Pair(first, second, weights[col*rowBytes:][:rowBytes])
					output[col], output[n+col] = float32(a), float32(b)
				}
			}
		}
		for ; j < hi; j++ {
			a, b := dotBF16Pair(first, second, weights[j*rowBytes:][:rowBytes])
			output[j], output[n+j] = float32(a), float32(b)
		}
	})
	return true
}

// directBF16F64Tile4x4 shares each weight conversion across four activation rows.
//
//go:noescape
func directBF16F64Tile4x4(x *float32, weights *byte, dst *float32, k, ldc int)

func bf16DecodeFourNative(input []float32, weights []byte, output []float32) bool {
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

// directBF16F64Tile8x4 widens each raw weight once for eight activation rows.
//
//go:noescape
func directBF16F64Tile8x4(x *float32, weights *byte, dst *float32, k, ldc int)

func bf16DecodeEightNative(input []float32, weights []byte, output []float32) bool {
	const columns = 4
	k, n := len(input)/8, len(output)/8
	if !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	rowBytes := 2 * k
	fallback := func(j int) {
		a, b, c, d, e, f, g, h := dotBF16Eight(input, weights[j*rowBytes:][:rowBytes], k)
		output[j], output[n+j], output[2*n+j], output[3*n+j] = float32(a), float32(b), float32(c), float32(d)
		output[4*n+j], output[5*n+j], output[6*n+j], output[7*n+j] = float32(e), float32(f), float32(g), float32(h)
	}
	qmatmulParallelChunksAligned(n, 8*k, columns, func(lo, hi int) {
		j := lo
		for ; j+columns <= hi; j += columns {
			directBF16F64Tile8x4(&input[0], &weights[j*rowBytes], &output[j], k, n)
			for col := j; col < j+columns; col++ {
				for row := range 8 {
					if math.IsNaN(float64(output[row*n+col])) {
						fallback(col)
						break
					}
				}
			}
		}
		for ; j < hi; j++ {
			fallback(j)
		}
	})
	return true
}

// The two- and one-row tail kernels need eight output columns.
func bf16DecodeMixedNative(input []float32, weights []byte, output []float32, m, n, k int) bool {
	columns := 4
	if m%4 != 0 {
		columns = 8
	}
	if !nativeLittleEndian || k < 4 || k%4 != 0 || n < columns {
		return false
	}
	var needsScalar atomic.Bool
	rowBytes := 2 * k
	qmatmulParallelChunksAligned(n, m*k, columns, func(lo, hi int) {
		col := lo
		for ; col+columns <= hi; col += columns {
			row := 0
			for ; row+8 <= m; row += 8 {
				for offset := 0; offset < columns; offset += 4 {
					j := col + offset
					directBF16F64Tile8x4(&input[row*k], &weights[j*rowBytes], &output[row*n+j], k, n)
				}
			}
			if row+4 <= m {
				for offset := 0; offset < columns; offset += 4 {
					j := col + offset
					directBF16F64Tile4x4(&input[row*k], &weights[j*rowBytes], &output[row*n+j], k, n)
				}
				row += 4
			}
			if row+2 <= m {
				directBF16F64Tile2x8(&input[row*k], &weights[col*rowBytes], &output[row*n+col], k, n)
				row += 2
			}
			if row < m {
				directBF16F64Tile1(&input[row*k], &weights[col*rowBytes], &output[row*n+col], k)
			}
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
