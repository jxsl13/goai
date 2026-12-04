//go:build goexperiment.simd

package cpu

import "simd/archsimd"

const groupedDecodeAvailable = true

type decodeVec struct{ lo, hi archsimd.Float64x2 }

func decodeLoadF32(src []float32) decodeVec {
	v := archsimd.LoadFloat32x4(src)
	return decodeVec{v.ConvertLo2ToFloat64(), v.HiToLo().ConvertLo2ToFloat64()}
}

func decodeLoadF64(src []float64) decodeVec {
	return decodeVec{archsimd.LoadFloat64x2(src), archsimd.LoadFloat64x2(src[2:])}
}

func decodeBroadcast(x float64) decodeVec {
	v := archsimd.BroadcastFloat64x2(x)
	return decodeVec{v, v}
}

func (x decodeVec) productAdd(y, acc decodeVec) decodeVec {
	return decodeVec{x.lo.MulAdd(y.lo, acc.lo), x.hi.MulAdd(y.hi, acc.hi)}
}

func decodeSums(a, b, c, d decodeVec) (out [4]float64) {
	ab := a.lo.ConcatAddPairs(a.hi).ConcatAddPairs(b.lo.ConcatAddPairs(b.hi))
	cd := c.lo.ConcatAddPairs(c.hi).ConcatAddPairs(d.lo.ConcatAddPairs(d.hi))
	ab.Store(out[:2])
	cd.Store(out[2:])
	return out
}

func (x decodeVec) store(out []float32) {
	lo := x.lo.ConvertToFloat32().ToBits().ReshapeToUint64s()
	hi := x.hi.ConvertToFloat32().ToBits().ReshapeToUint64s()
	lo.InterleaveEven(hi).ReshapeToUint32s().BitsToFloat32().Store(out)
}
