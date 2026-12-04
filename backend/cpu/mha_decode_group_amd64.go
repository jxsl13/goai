//go:build goexperiment.simd

package cpu

import "simd/archsimd"

var groupedDecodeAvailable = archsimd.X86.AVX2()

type decodeVec struct{ v archsimd.Float64x4 }

func decodeLoadF32(src []float32) decodeVec {
	return decodeVec{archsimd.LoadFloat32x4(src).ConvertToFloat64()}
}
func decodeLoadF64(src []float64) decodeVec { return decodeVec{archsimd.LoadFloat64x4(src)} }
func decodeBroadcast(x float64) decodeVec   { return decodeVec{archsimd.BroadcastFloat64x4(x)} }

func decodeSums(a, b, c, d decodeVec) (out [4]float64) {
	ab := a.v.ConcatAddPairsGrouped(b.v)
	cd := c.v.ConcatAddPairsGrouped(d.v)
	ab.GetLo().Add(ab.GetHi()).Store(out[:2])
	cd.GetLo().Add(cd.GetHi()).Store(out[2:])
	return out
}

func (x decodeVec) store(out []float32) { x.v.ConvertToFloat32().Store(out) }
