//go:build goexperiment.simd

package cpu

import (
	"math"
	"simd/archsimd"
)

const mhaTrimCausalBackward = true

func mhaExceptionalF32(x []float32, rejectNegativeZero bool) bool {
	exponent := archsimd.BroadcastUint32x4(0x7f800000)
	sign := archsimd.BroadcastUint32x4(1 << 31)
	zero := archsimd.BroadcastUint32x4(0)
	ones := archsimd.BroadcastUint32x4(^uint32(0))
	var bad archsimd.Mask32x4
	i := 0
	if rejectNegativeZero {
		for ; i+3 < len(x); i += 4 {
			bits := archsimd.LoadFloat32x4(x[i:]).ToBits()
			bad = bad.Or(bits.And(exponent).Equal(exponent)).Or(bits.Equal(sign))
		}
	} else {
		for ; i+3 < len(x); i += 4 {
			bits := archsimd.LoadFloat32x4(x[i:]).ToBits()
			bad = bad.Or(bits.And(exponent).Equal(exponent))
		}
	}
	if ones.IfElse(bad, zero).ReduceMax() != 0 {
		return true
	}
	for _, val := range x[i:] {
		bits := math.Float32bits(val)
		if bits&0x7f800000 == 0x7f800000 || rejectNegativeZero && bits == 1<<31 {
			return true
		}
	}
	return false
}
