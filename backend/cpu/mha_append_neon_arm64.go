//go:build !goexperiment.simd

package cpu

import (
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// NewAppendOnlyAttention prepares one single-sequence FP32 attention kernel.
// The sequence's existing key and value rows must stay unchanged.
func (b *Backend) NewAppendOnlyAttention(dtype tensor.Dtype) (backend.Kernel, bool) {
	if dtype != tensor.F32 {
		return nil, false
	}
	var cache finiteAttentionPrefix
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		if len(in) != 3 || in[1].Ndim() != 2 || in[1].Shape()[0] < cache.rows ||
			in[1].Shape()[1] != cache.width {
			cache = finiteAttentionPrefix{}
		}
		return mhaForwardCPU(ctx, in, attrs, nil, cache.decode)
	}, true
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
	start, end := geo.bounds(0)
	if start == end {
		clear(out[:geo.dm])
		return
	}
	parallelWork(geo.heads/2, 2*geo.sk*geo.dk, func(lo, hi int) {
		work := getF64Raw(2 * geo.sk)
		defer putF64(work)
		scores := *work
		for pair := lo; pair < hi; pair++ {
			head := 2 * pair
			kvOff := (head / geo.rep) * geo.dk
			q0, q1 := q[head*geo.dk:][:geo.dk], q[(head+1)*geo.dk:][:geo.dk]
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
				peak := math.Inf(-1)
				for i, v := range weights {
					weighted := v * geo.scale
					weights[i] = weighted
					if weighted > peak {
						peak = weighted
					}
				}
				sum := simd.ExpSumF64(weights, weights, peak)
				divideAttentionRow(weights, sum)
			}
			mhaWeightedValuesPairF32NEON(&out[head*geo.dk], &out[(head+1)*geo.dk], &v[start*geo.kvDM+kvOff],
				&scores[start], &scores[geo.sk+start], geo.dk, geo.kvDM, end-start)
		}
	})
}

type finiteAttentionPrefix struct {
	rows, width int
	nonfinite   bool
}

func (c *finiteAttentionPrefix) decode(q, k, v, out []float32, geo mhaGeo) bool {
	if geo.sq != 1 || geo.sk < 128 || geo.dk < 32 || geo.dk%32 != 0 ||
		geo.slopes != nil || !(geo.scale > 0 && geo.scale <= 1) {
		return false
	}
	start, end := c.rows*geo.kvDM, geo.sk*geo.kvDM
	c.nonfinite = c.nonfinite || !mhaFiniteInputs(k[start:end], v[start:end])
	c.rows, c.width = geo.sk, geo.kvDM
	if c.nonfinite || !mhaFiniteInputs(q[:geo.dm]) {
		return false
	}
	// Pair only within a KV head and keep enough pairs to fill the worker budget.
	if geo.rep%2 == 0 && geo.heads/2 >= runtime.GOMAXPROCS(0) {
		mhaApplyNEONPairs(q, k, v, out, geo)
	} else {
		mhaApplyVector(q, k, v, out, geo, &mhaF32NEON, simd.ExpSumF64)
	}
	return true
}
