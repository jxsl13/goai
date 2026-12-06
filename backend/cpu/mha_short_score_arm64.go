//go:build goexperiment.simd

package cpu

import "math"

// scoreShortMHA keeps dot4's lanes and reduction order for the 64- and
// 128-wide heads of short prompts, sharing each widened query load across keys.
func scoreShortMHA(row, q []float64, k []float32, g mhaGeo, h, i, jmin, jmax, kvOff, dk int) (float64, bool) {
	if g.sq >= mhaGemmMinSeq || (dk != 64 && dk != 128) {
		return 0, false
	}
	peak := math.Inf(-1)
	offset := g.off + i
	store := func(j int, v float64) {
		v *= g.scale
		if g.slopes != nil {
			v += g.slopes[h] * float64(j-offset)
		}
		row[j] = v
		if v > peak {
			peak = v
		}
	}
	j := jmin
	for ; j+3 < jmax; j += 4 {
		base := j*g.kvDM + kvOff
		k0, k1 := k[base:][:dk], k[base+g.kvDM:][:dk]
		k2, k3 := k[base+2*g.kvDM:][:dk], k[base+3*g.kvDM:][:dk]
		var a, b, c, d decodeVec
		for i := 0; i < dk; i += 4 {
			x := decodeLoadF64(q[i:])
			a = decodeLoadF32(k0[i:]).productAdd(x, a)
			b = decodeLoadF32(k1[i:]).productAdd(x, b)
			c = decodeLoadF32(k2[i:]).productAdd(x, c)
			d = decodeLoadF32(k3[i:]).productAdd(x, d)
		}
		values := decodeSums(a, b, c, d)
		for i, v := range values {
			store(j+i, v)
		}
	}
	for ; j+1 < jmax; j += 2 {
		base := j*g.kvDM + kvOff
		k0, k1 := k[base:][:dk], k[base+g.kvDM:][:dk]
		var a, b decodeVec
		for i := 0; i < dk; i += 4 {
			x := decodeLoadF64(q[i:])
			a = decodeLoadF32(k0[i:]).productAdd(x, a)
			b = decodeLoadF32(k1[i:]).productAdd(x, b)
		}
		values := decodeSums(a, b, decodeVec{}, decodeVec{})
		store(j, values[0])
		store(j+1, values[1])
	}
	for ; j < jmax; j++ {
		base := j*g.kvDM + kvOff
		v := k[base:][:dk]
		var a decodeVec
		for i := 0; i < dk; i += 4 {
			a = decodeLoadF32(v[i:]).productAdd(decodeLoadF64(q[i:]), a)
		}
		store(j, decodeSums(a, decodeVec{}, decodeVec{}, decodeVec{})[0])
	}
	return peak, true
}
