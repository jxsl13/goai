package cpu

import (
	"math"

	"github.com/jxsl13/goai/internal/simd"
)

const mhaAMXF32MinSeq = 128

var mhaForwardF32AMX func(q, k, v, out []float32, geo mhaGeo) bool
var mhaForwardF64AMX func(q, k, v, out []float64, geo mhaGeo) bool
var mhaBackwardF32AMX func(q, k, v, g, dq, dk, dv []float32, geo mhaGeo) bool
var mhaBackwardF64AMX func(q, k, v, g, dq, dk, dv []float64, geo mhaGeo) bool

// scaleAttentionScores updates finite scores in place and returns the first
// maximum. Equal values are interchangeable except for the sign of zero.
func scaleAttentionScores(scores []float64, scale float64) float64 {
	peak, prefix := scaleAttentionPrefix(scores, scale)
	if prefix == 0 {
		peak = math.Inf(-1)
	}
	for i := prefix; i < len(scores); i++ {
		weighted := scores[i] * scale
		scores[i] = weighted
		if weighted > peak {
			peak = weighted
		}
	}
	if prefix != 0 && peak == 0 {
		for _, score := range scores {
			if score == 0 {
				return score
			}
		}
	}
	return peak
}

// mhaForwardF32Native reuses the four-lane scores and keeps the value
// accumulators in float64 until the output store.
func mhaForwardF32Native(q, k, v, out []float32, geo mhaGeo) bool {
	return mhaForwardVector(q, k, v, out, geo, mhaF32Vector, mhaFiniteInputs, simd.ExpSumF64)
}

func mhaForwardVector[T float32 | float64](q, k, v, out []T, geo mhaGeo, kernels *mhaVectorKernels[T], bounded func(...[]T) bool, expSum func([]float64, []float64, float64) float64) bool {
	dk := geo.dk
	if kernels == nil || geo.sq < 128 || geo.sk < 128 || dk < 32 || dk%32 != 0 ||
		geo.slopes != nil || !(geo.scale > 0 && geo.scale <= 1) ||
		!bounded(q[:geo.sq*geo.dm], k[:geo.sk*geo.kvDM], v[:geo.sk*geo.kvDM]) {
		return false
	}
	// Pairing has a measurable end-to-end benefit on long prompt batches.
	const pairedMinQueries = 512
	if kernels.pairedForward != nil && geo.sq >= pairedMinQueries && geo.rep%2 == 0 {
		kernels.pairedForward(q, k, v, out, geo)
		return true
	}
	mhaApplyVector(q, k, v, out, geo, kernels, expSum)
	return true
}

func mhaApplyVector[T float32 | float64](q, k, v, out []T, geo mhaGeo, kernels *mhaVectorKernels[T], expSum func([]float64, []float64, float64) float64) {
	dk := geo.dk
	parallelWork(geo.heads*geo.sq, geo.sk*dk, func(lo, hi int) {
		work := getF64Raw(geo.sk)
		defer putF64(work)
		scratch := *work
		for t := lo; t < hi; t++ {
			h, i := t/geo.sq, t%geo.sq
			jmin, jmax := geo.bounds(i)
			qbase := i*geo.dm + h*dk
			dst := out[qbase:][:dk]
			if jmin == jmax {
				clear(dst)
				continue
			}
			row := scratch
			if saved := geo.savedF64.row(h, i); saved != nil {
				row = saved
			}
			kvOff := (h / geo.rep) * dk
			peak := kernels.scoreRow(row, q[qbase:][:dk], k, geo, jmin, jmax, kvOff)
			weights := row[jmin:jmax]
			sum := expSum(weights, weights, peak)
			divideAttentionRow(weights, sum)
			kernels.weightedValues(&dst[0], &v[jmin*geo.kvDM+kvOff], &weights[0], dk, geo.kvDM, len(weights))
		}
	})
}
