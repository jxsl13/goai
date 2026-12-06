//go:build goexperiment.simd && bf16dot

package cpu

import "math"

//go:noescape
func hasBF16Dot() bool

//go:noescape
func bf16DotTile(input *uint32, weight *uint16, output *float32, pairs int)

//go:noescape
func bf16DotTile2(input *uint32, weight *uint16, output *float32, pairs, stride int)

//go:noescape
func bf16DotTile4(input *uint32, weight *uint16, output *float32, pairs, stride int)

var residentBF16DotSupported = gemmHasAVX512 && hasBF16Dot()

func prepareResidentBF16Dot(packed []uint16, k, n int) []uint16 {
	if !residentBF16DotSupported || k%2 != 0 {
		return nil
	}
	for _, bits := range packed {
		exponent := bits & 0x7f80
		if exponent == 0x7f80 || exponent == 0 && bits&0x7f != 0 {
			return nil
		}
	}
	const tile = checkpointBF16Columns
	out := make([]uint16, len(packed))
	parallelWork(n/tile, k*tile, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			base := t * k * tile
			for i := 0; i < k; i += 2 {
				src := base + i*tile
				for j := range tile {
					out[src+2*j] = packed[src+j]
					out[src+2*j+1] = packed[src+tile+j]
				}
			}
		}
	})
	return out
}

func residentBF16DotInput(x []float32) []uint32 {
	out := make([]uint32, len(x)/2)
	for i := range out {
		lo, hi := bf16DotRound(x[2*i]), bf16DotRound(x[2*i+1])
		if lo&0x7f80 == 0x7f80 || hi&0x7f80 == 0x7f80 ||
			lo&0x7f80 == 0 && math.Float32bits(x[2*i])&0x7fffffff != 0 ||
			hi&0x7f80 == 0 && math.Float32bits(x[2*i+1])&0x7fffffff != 0 {
			return nil
		}
		out[i] = uint32(lo) | uint32(hi)<<16
	}
	return out
}

func bf16DotRound(v float32) uint16 {
	bits := math.Float32bits(v)
	if bits&0x7f800000 == 0x7f800000 {
		return uint16(bits>>16) | 0x7f80
	}
	return uint16((bits + 0x7fff + (bits>>16)&1) >> 16)
}

func residentBF16DotProduct(input []uint32, weights []uint16, output []float32, k, lo, hi int) {
	const tile = checkpointBF16Columns
	for t := lo; t < hi; t++ {
		bf16DotTile(&input[0], &weights[t*k*tile], &output[t*tile], k/2)
	}
}

func residentBF16DotBatch(input []uint32, weights []uint16, output []float32, m, n, k int) {
	const tile = checkpointBF16Columns
	pairs := k / 2
	parallelWork(n/tile, m*k*tile, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			weight := &weights[t*k*tile]
			row := 0
			for ; row+4 <= m; row += 4 {
				bf16DotTile4(&input[row*pairs], weight, &output[row*n+t*tile], pairs, n)
			}
			for ; row+2 <= m; row += 2 {
				bf16DotTile2(&input[row*pairs], weight, &output[row*n+t*tile], pairs, n)
			}
			if row < m {
				bf16DotTile(&input[row*pairs], weight, &output[row*n+t*tile], pairs)
			}
		}
	})
}
