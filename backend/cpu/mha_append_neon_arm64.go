//go:build !goexperiment.simd

package cpu

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

func newAppendOnlyForward() appendOnlyForward {
	var cache finiteAttentionPrefix
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs, out *tensor.Tensor) (*tensor.Tensor, error) {
		if len(in) != 3 || in[1].Ndim() != 2 || in[1].Shape()[0] < cache.rows ||
			in[1].Shape()[1] != cache.width {
			cache = finiteAttentionPrefix{}
		}
		return mhaForwardCPU(ctx, in, attrs, nil, cache.decode, out)
	}
}

type finiteAttentionPrefix struct {
	rows, width int
	nonfinite   bool
}

const mhaLongDecodeMinKeys = 1024

func (c *finiteAttentionPrefix) decode(q, k, v, out []float32, geo mhaGeo, work appendAttentionWork) bool {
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
	workers := runtime.GOMAXPROCS(0)
	start, end = geo.bounds(0)
	long := end-start >= mhaLongDecodeMinKeys
	paired := geo.rep%2 == 0 && geo.heads/2 >= workers
	// Native pairs use both performance clusters when the visible window
	// has enough work to keep the wider team busy.
	if paired && work.team != nil &&
		work.team.RunAppendAttentionRows(geo.heads/2, long, mhaNEONPairRows(q, k, v, out, geo)) {
		return true
	}
	work.park()
	if long && geo.dk <= mhaFourHeadMaxWidth && geo.rep%4 == 0 && geo.heads/4 >= workers {
		mhaApplyNEONFourHeads(q, k, v, out, geo, start, end)
	} else if paired {
		mhaApplyNEONPairs(q, k, v, out, geo)
	} else {
		mhaApplyVector(q, k, v, out, geo, &mhaF32NEON, simd.ExpSumF64)
	}
	return true
}

const mhaFourHeadMaxWidth = 128

//go:noescape
func mhaScoresFourQueriesNEON(queries *float64, keys *float32, scores *float64, dk, keyStride, scoreStride, count int)

//go:noescape
func mhaWeightedValuesFourHeadsNEON(out, values *float32, weights *float64, dk, keyStride, scoreStride, count int)

// mhaApplyNEONFourHeads handles one query row and four heads sharing a KV head.
func mhaApplyNEONFourHeads(q, k, v, out []float32, g mhaGeo, start, end int) {
	bulk := (end - start) &^ 1
	parallelWork(g.heads/4, 4*(end-start)*g.dk, func(lo, hi int) {
		work := getF64Raw(4 * g.sk)
		defer putF64(work)
		scores := *work
		var widened [4][mhaFourHeadMaxWidth]float64
		for group := lo; group < hi; group++ {
			head := group * 4
			base := head * g.dk
			kvOff := (head / g.rep) * g.dk
			qh := q[base:][:4*g.dk]
			for h := range 4 {
				for i, x := range qh[h*g.dk:][:g.dk] {
					widened[h][i] = float64(x)
				}
			}
			mhaScoresFourQueriesNEON(&widened[0][0], &k[start*g.kvDM+kvOff], &scores[start], g.dk, g.kvDM, g.sk, bulk)
			for h := range 4 {
				row := scores[h*g.sk:][:g.sk]
				if start+bulk != end {
					row[end-1] = dot4T(qh[h*g.dk:][:g.dk], k[(end-1)*g.kvDM+kvOff:][:g.dk])
				}
				weights := row[start:end]
				peak := scaleAttentionScores(weights, g.scale)
				divideAttentionRow(weights, simd.ExpSumF64(weights, weights, peak))
			}
			mhaWeightedValuesFourHeadsNEON(&out[base], &v[start*g.kvDM+kvOff], &scores[start], g.dk, g.kvDM, g.sk, end-start)
		}
	})
}
