//go:build goexperiment.simd && bf16dot

package cpu

import "math"

//go:noescape
func hasBF16Dot() bool

//go:noescape
func bf16DotRows4(input *uint32, weight *uint16, output *float32, blocks, rowBytes int)

var residentBF16DotSupported = gemmHasAVX512 && hasBF16Dot()

func prepareResidentBF16Dot(packed []uint16, k, n int) []uint16 {
	if !residentBF16DotSupported || k%32 != 0 {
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
			for col := range tile {
				dst := out[base+col*k:][:k]
				for feature := range k {
					dst[feature] = packed[base+feature*tile+col]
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
		for col := t * tile; col < (t+1)*tile; col += 4 {
			bf16DotRows4(&input[0], &weights[col*k], &output[col], k/32, 2*k)
		}
	}
}
