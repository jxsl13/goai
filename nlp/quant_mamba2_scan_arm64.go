//go:build goexperiment.simd

package nlp

import "simd/archsimd"

// Keep independent output channels in lanes, accumulating state indices in
// order. ARM64 rounds decay*state before fusing the input contribution.
func scanMambaChannels(result, state, x, b, c []float64, decay float64) int {
	d := archsimd.BroadcastFloat64x2(decay)
	width := len(x)
	end := width &^ 7
	for j := 0; j < end; j += 8 {
		v := x[j:][:8]
		x0, x1 := archsimd.LoadFloat64x2(v), archsimd.LoadFloat64x2(v[2:])
		x2, x3 := archsimd.LoadFloat64x2(v[4:]), archsimd.LoadFloat64x2(v[6:])
		var a0, a1, a2, a3 archsimd.Float64x2
		for i, bi := range b {
			h := state[i*width+j:][:8]
			bv, cv := archsimd.BroadcastFloat64x2(bi), archsimd.BroadcastFloat64x2(c[i])
			h0 := bv.MulAdd(x0, d.Mul(archsimd.LoadFloat64x2(h)))
			h1 := bv.MulAdd(x1, d.Mul(archsimd.LoadFloat64x2(h[2:])))
			h2 := bv.MulAdd(x2, d.Mul(archsimd.LoadFloat64x2(h[4:])))
			h3 := bv.MulAdd(x3, d.Mul(archsimd.LoadFloat64x2(h[6:])))
			h0.Store(h)
			h1.Store(h[2:])
			h2.Store(h[4:])
			h3.Store(h[6:])
			a0 = cv.MulAdd(h0, a0)
			a1 = cv.MulAdd(h1, a1)
			a2 = cv.MulAdd(h2, a2)
			a3 = cv.MulAdd(h3, a3)
		}
		dst := result[j:][:8]
		a0.Store(dst)
		a1.Store(dst[2:])
		a2.Store(dst[4:])
		a3.Store(dst[6:])
	}
	return end
}
