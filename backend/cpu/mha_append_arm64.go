//go:build goexperiment.simd

package cpu

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// NewAppendOnlyAttention retains head-major keys for long FP32 grouped-query
// decode streams. The kernel belongs to one layer of one sequence.
func (b *Backend) NewAppendOnlyAttention(dtype tensor.Dtype) (backend.Kernel, bool) {
	if dtype != tensor.F32 {
		return nil, false
	}
	var cache groupedKeyCache
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		// A shorter prefix can be followed by different rows even if the
		// intervening call takes an ordinary path (for example short attention).
		if len(in) != 3 || in[1].Ndim() != 2 || in[1].Shape()[0] < cache.rows {
			cache = groupedKeyCache{}
		}
		return mhaForwardCPU(ctx, in, attrs, cache.update)
	}, true
}

type groupedKeyCache struct {
	data                       []float32
	rows, capacity, width, dim int
}

func (c *groupedKeyCache) update(src []float32, g mhaGeo) ([]float32, int) {
	if c.width != g.kvDM || c.dim != g.dk {
		*c = groupedKeyCache{width: g.kvDM, dim: g.dk}
	}
	heads := g.kvDM / g.dk
	if g.sk > c.capacity {
		// Keep the initial reserve small for streams with a large prefill.
		// Subsequent growth amortizes the cost of copying the prefix.
		limit := math.MaxInt / 4 / g.kvDM
		reserve := 64
		if c.capacity > 0 {
			reserve = max(reserve, c.capacity/4)
		}
		capacity := g.sk + min(reserve, limit-g.sk)
		next := make([]float32, capacity*g.kvDM)
		for h := range heads {
			srcBase := h * c.capacity * g.dk
			copy(next[h*capacity*g.dk:], c.data[srcBase:srcBase+c.rows*g.dk])
		}
		c.data, c.capacity = next, capacity
	}
	for row := c.rows; row < g.sk; row++ {
		for h := range heads {
			from := row*g.kvDM + h*g.dk
			to := (h*c.capacity + row) * g.dk
			copy(c.data[to:to+g.dk], src[from:from+g.dk])
		}
	}
	c.rows = g.sk
	return c.data, c.capacity * g.dk
}
