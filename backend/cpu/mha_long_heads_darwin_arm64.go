//go:build cgo && goexperiment.simd

package cpu

import "simd/archsimd"

// For the measured long M2 shapes, each worker can keep a head's partials
// and running gradients together. Bands are added in the same ascending
// order as the compact reduction. The caller has already checked finite
// Q/dO, so each band writes only the keys it can attend to.
func mhaBwdLongHeads(q, g, dQ, dK, dV, pack []float32, geo mhaGeo, bands int, saved *gptSavedAttention) bool {
	seq, dk, kvDM := geo.sq, geo.dk, geo.kvDM
	if geo.rep != 1 || seq < 3072 || seq > 4096 ||
		geo.heads < 8 || !mhaAcceleratedBand(geo) {
		return false
	}

	span := seq * dk
	parallelWork(geo.heads, seq*seq*dk, func(lo, hi int) {
		buf := getF32Raw(4 * span)
		defer putF32(buf)
		pk, pv := (*buf)[:span], (*buf)[span:2*span]
		sk, sv := (*buf)[2*span:3*span], (*buf)[3*span:]
		for h := lo; h < hi; h++ {
			clear(sk)
			clear(sv)
			for band := range bands {
				i0 := band * mhaBwdBandRows
				iN := min(mhaBwdBandRows, seq-i0)
				live := (i0 + iN) * dk
				mhaBwdGemmBand(q, g, dQ, pack, pk[:live], pv[:live], geo, h, i0, iN, saved)
				for i := 0; i < live; i += 4 {
					archsimd.LoadFloat32x4(sk[i:]).Add(archsimd.LoadFloat32x4(pk[i:])).Store(sk[i:])
					archsimd.LoadFloat32x4(sv[i:]).Add(archsimd.LoadFloat32x4(pv[i:])).Store(sv[i:])
				}
			}
			for row := range seq {
				base, start := row*kvDM+h*dk, row*dk
				copy(dK[base:][:dk], sk[start:][:dk])
				copy(dV[base:][:dk], sv[start:][:dk])
			}
		}
	})
	return true
}
