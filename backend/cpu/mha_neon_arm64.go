//go:build !goexperiment.simd

package cpu

import "github.com/jxsl13/goai/internal/simd"

//go:noescape
func mhaKeys4F32NEON(k, q *float32, dq, dkAcc *float64, dk, stride int, d0, d1, d2, d3 float64)

//go:noescape
func mhaValues4F32NEON(v, grad *float32, dv, dA *float64, dk, stride int, a0, a1, a2, a3 float64)

//go:noescape
func mhaScoresF32NEON(q, k *float32, scores *float64, dk, stride, count int)

//go:noescape
func mhaWeightedValuesF32NEON(out, values *float32, weights *float64, dk, stride, count int)

//go:noescape
func mhaKeys4F64NEON(k, q *float64, dq, dkAcc *float64, dk, stride int, d0, d1, d2, d3 float64)

//go:noescape
func mhaValues4F64NEON(v, grad *float64, dv, dA *float64, dk, stride int, a0, a1, a2, a3 float64)

//go:noescape
func mhaScoresF64NEON(q, k *float64, scores *float64, dk, stride, count int)

//go:noescape
func mhaWeightedValuesF64NEON(out, values *float64, weights *float64, dk, stride, count int, accumulate bool)

func mhaWeightedValuesF64(out, values *float64, weights *float64, dk, stride, count int) {
	mhaWeightedValuesF64NEON(out, values, weights, dk, stride, count, false)
}

// mhaScoresPairF32NEON scores whole groups of four keys for two query heads.
//
//go:noescape
func mhaScoresPairF32NEON(q0, q1, keys *float32, scores0, scores1 *float64, dk, stride, count int)

// mhaWeightedValuesPairF32NEON uses a shared KV head for two value sums.
//
//go:noescape
func mhaWeightedValuesPairF32NEON(out0, out1, values *float32, weights0, weights1 *float64, dk, stride, count int)

// Process query heads in pairs so conversion and memory loads of each shared
// key or value can feed both heads' independent float64 reductions.
func mhaApplyNEONPairs(q, k, v, out []float32, geo mhaGeo) {
	mhaApplyNEONPairsWithWork(q, k, v, out, geo, appendAttentionWork{})
}

func mhaApplyNEONPairsWithWork(q, k, v, out []float32, geo mhaGeo, attentionWork appendAttentionWork) {
	scoreSize := 2 * geo.sk
	scratchSize := scoreSize
	if geo.sq == 1 {
		// Reserve 64 keys at a time so successive decode rows can reuse
		// the pooled buffer as the KV cache grows.
		const scoresPerBlock = 2 * 64
		scratchSize = (scoreSize + scoresPerBlock - 1) &^ (scoresPerBlock - 1)
	}
	run := func(lo, hi int) {
		work := getF64Raw(scratchSize)
		defer putF64(work)
		scores := (*work)[:scoreSize]
		for task := lo; task < hi; task++ {
			pair, row := task/geo.sq, task%geo.sq
			head := 2 * pair
			base := row*geo.dm + head*geo.dk
			start, end := geo.bounds(row)
			if start == end {
				clear(out[base : base+2*geo.dk])
				continue
			}
			kvOff := (head / geo.rep) * geo.dk
			q0, q1 := q[base:][:geo.dk], q[base+geo.dk:][:geo.dk]
			score0, score1 := scores[:geo.sk], scores[geo.sk:][:geo.sk]
			bulk := (end - start) &^ 3
			if bulk > 0 {
				mhaScoresPairF32NEON(&q0[0], &q1[0], &k[start*geo.kvDM+kvOff], &score0[start], &score1[start], geo.dk, geo.kvDM, bulk)
			}
			for j := start + bulk; j < end; j++ {
				key := k[j*geo.kvDM+kvOff:][:geo.dk]
				score0[j], score1[j] = dot4T(q0, key), dot4T(q1, key)
			}
			for _, score := range [2][]float64{score0, score1} {
				weights := score[start:end]
				peak := scaleAttentionScores(weights, geo.scale)
				sum := simd.ExpSumF64(weights, weights, peak)
				divideAttentionRow(weights, sum)
			}
			mhaWeightedValuesPairF32NEON(&out[base], &out[base+geo.dk], &v[start*geo.kvDM+kvOff],
				&scores[start], &scores[geo.sk+start], geo.dk, geo.kvDM, end-start)
		}
	}
	pairs := geo.heads / 2 * geo.sq
	if attentionWork.team != nil && attentionWork.team.RunAppendAttentionRows(pairs, run) {
		return
	}
	attentionWork.park()
	parallelWork(pairs, 2*geo.sk*geo.dk, run)
}

var mhaF32NEON = mhaVectorKernels[float32]{
	keys: mhaKeys4F32NEON, values: mhaValues4F32NEON, scores: mhaScoresF32NEON,
	weightedValues: mhaWeightedValuesF32NEON, pairedForward: mhaApplyNEONPairs, grouped: true,
}

var mhaF64NEON = mhaVectorKernels[float64]{
	keys: mhaKeys4F64NEON, values: mhaValues4F64NEON, scores: mhaScoresF64NEON,
	weightedValues: mhaWeightedValuesF64,
}

func init() {
	mhaF32Vector = &mhaF32NEON
	mhaF64Vector = &mhaF64NEON
}
