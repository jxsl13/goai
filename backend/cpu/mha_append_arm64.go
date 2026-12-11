//go:build goexperiment.simd

package cpu

import (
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
		return mhaForwardCPU(ctx, in, attrs, cache.update, nil)
	}, true
}

type groupedKeyCache struct {
	blocks           [][]float32
	rows, width, dim int
}

func (c *groupedKeyCache) update(src []float32, g mhaGeo) [][]float32 {
	if c.width != g.kvDM || c.dim != g.dk {
		*c = groupedKeyCache{width: g.kvDM, dim: g.dk}
	}
	heads := g.kvDM / g.dk
	for c.rows < g.sk {
		index, first := c.rows/decodeKeyBlockRows, c.rows%decodeKeyBlockRows
		if index == len(c.blocks) {
			c.blocks = append(c.blocks, make([]float32, decodeKeyBlockRows*g.kvDM))
		}
		block := c.blocks[index]
		count := min(g.sk-c.rows, decodeKeyBlockRows-first)
		for row := range count {
			for h := range heads {
				from := (c.rows+row)*g.kvDM + h*g.dk
				to := (h*decodeKeyBlockRows + first + row) * g.dk
				copy(block[to:to+g.dk], src[from:from+g.dk])
			}
		}
		c.rows += count
	}
	return c.blocks
}
