//go:build !goexperiment.simd

package cpu

import (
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
