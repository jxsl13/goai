//go:build goexperiment.simd && bf16half

package cpu

import "math"

//go:noescape
func checkpointHalfTile(x *float32, weights *uint16, dst *float32, features int)

func prepareCheckpointHalf(weights []uint16) ([]uint16, float32) {
	if !gemmHasAVX512 {
		return nil, 0
	}
	var largest uint16
	for _, v := range weights {
		largest = max(largest, v&0x7fff)
	}
	if largest < 0x0080 || largest >= 0x7f80 {
		return nil, 0
	}
	shift := 142 - int(largest>>7)
	// Inverse powers outside this interval would themselves be subnormal
	// or infinite as F32.
	if shift < -126 || shift > 126 {
		return nil, 0
	}
	out := make([]uint16, len(weights))
	for i, v := range weights {
		sign := v & 0x8000
		if v&0x7fff == 0 {
			out[i] = sign
			continue
		}
		exponent := int((v >> 7) & 255)
		if exponent == 0 {
			return nil, 0
		}
		halfExponent := exponent + shift - 112
		fraction := (v & 127) << 3
		if halfExponent >= 1 {
			out[i] = sign | uint16(halfExponent)<<10 | fraction
			continue
		}
		shift := 1 - halfExponent
		mantissa := fraction | 0x400
		if shift > 10 || mantissa&((1<<shift)-1) != 0 {
			return nil, 0
		}
		out[i] = sign | mantissa>>shift
	}
	return out, float32(math.Ldexp(1, -shift))
}

func checkpointHalfActivations(input, scaled []float32, multiplier float32) bool {
	for i, v := range input {
		p := v * multiplier
		abs := math.Float32bits(p) & 0x7fffffff
		if abs >= 0x7f800000 || abs < 0x00800000 && v != 0 {
			return false
		}
		scaled[i] = p
	}
	return true
}

func (w *residentBF16Weight) halfSingle(input, dst []float32, lo, hi int) {
	const tile = checkpointBF16Columns
	for t := lo; t < hi; t++ {
		checkpointHalfTile(&input[0], &w.half[t*w.k*tile], &dst[t*tile], w.k)
	}
}
