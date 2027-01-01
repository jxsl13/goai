package nn

import (
	"math"
	"runtime"
)

const adamBlock = 256

// A cold block has two positive-zero moments. With ordinary AdamW
// coefficients, a positive-zero gradient leaves both moments unchanged
// and the parameter update reduces exactly to multiplication by decay.
func adamSparseCandidate(g []float32, active []bool, r *adamF32Coefficients) bool {
	if !(r.beta1 >= 0 && r.beta1 < 1 && r.beta2 >= 0 && r.beta2 < 1 &&
		r.eps >= 0x1p-126 && r.lr <= math.MaxFloat32 && !math.Signbit(float64(r.lr)) &&
		r.decay > 0 && r.decay <= math.MaxFloat32 && r.invCorrection1 > 0 && r.invCorrection1 <= math.MaxFloat32 &&
		r.invCorrection2 > 0 && r.invCorrection2 <= math.MaxFloat32) {
		return false
	}
	// Sample only to choose the algorithm. Every skipped block is
	// checked in full, including the sign bit of each gradient.
	busy := 0
	for i := range 16 {
		k := i * len(active) / 16
		if active[k] || g[k*adamBlock] != 0 {
			busy++
		}
	}
	return busy < 8
}

func adamSparseStep(p, g, m, v []float32, active []bool, r adamF32Coefficients) {
	if runtime.GOMAXPROCS(0) == 1 {
		adamSparseRange(p, g, m, v, active, &r, 0, len(active))
		return
	}
	adamSparseParallel(p, g, m, v, active, r)
}

func adamSparseParallel(p, g, m, v []float32, active []bool, r adamF32Coefficients) {
	parStepRows(len(active), len(g), func(lo, hi int) { adamSparseRange(p, g, m, v, active, &r, lo, hi) })
}

func adamSparseRange(p, g, m, v []float32, active []bool, r *adamF32Coefficients, lo, hi int) {
	for k := lo; k < hi; k++ {
		start := k * adamBlock
		end := min(start+adamBlock, len(g))
		if !active[k] && end-start == adamBlock && adamColdBlock(&p[start], &g[start], r.decay) {
			continue
		}
		active[k] = true
		adamF32Range(p[start:end], g[start:end], m[start:end], v[start:end], r, true)
	}
}

//go:noescape
func adamColdBlock(p, grad *float32, decay float32) bool
