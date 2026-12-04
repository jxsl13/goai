//go:build blas && cgo && (darwin || linux)

package blas

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// Each prepared kernel owns a single head-major copy of an append-only
// stream. The ordinary operator always reads its caller's current views.
func (provider) NewAppendOnlyAttention(dtype tensor.Dtype) (backend.Kernel, bool) {
	if dtype != tensor.F32 {
		return nil, false
	}
	var cache attentionCache
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		if out := decodeAttentionWithCache(ctx, in, attrs, &cache); out != nil {
			return []*tensor.Tensor{out}, nil
		}
		return ordinaryAttention(ctx, in, attrs)
	}, true
}

type attentionCache struct {
	k, v                       []float64
	rows, capacity, heads, dim int
	lastInvalid                int // one-based row of the latest nonfinite K/V value
}

// update widens appended rows from the supplied views. A truncation or a
// different head geometry rebuilds the packed history.
func (c *attentionCache) update(k, v *tensor.Tensor, heads, dim int) bool {
	rows := k.Shape()[0]
	width := heads * dim
	if rows > math.MaxInt/16/width {
		return false
	}
	if heads != c.heads || dim != c.dim || rows < c.rows {
		*c = attentionCache{heads: heads, dim: dim}
	}
	if rows > c.capacity {
		limit := math.MaxInt / 16 / width
		size := max(rows, min(8, limit))
		if c.capacity > 0 {
			// Grow more gradually after the first short prefixes to bound
			// retained space while keeping total copy work linear.
			extra := min(c.capacity, max(256, c.capacity/2), limit-c.capacity)
			size = max(size, c.capacity+extra)
		}
		all := make([]float64, 2*size*width)
		keys, values := all[:size*width:size*width], all[size*width:]
		for h := range heads {
			from, to := h*c.capacity*dim, h*size*dim
			copy(keys[to:], c.k[from:from+c.rows*dim])
			copy(values[to:], c.v[from:from+c.rows*dim])
		}
		c.k, c.v, c.capacity = keys, values, size
	}
	ks, vs := k.Storage().F32(), v.Storage().F32()
	for i := c.rows; i < rows; i++ {
		ki, vi := k.Offset()+i*k.Strides()[0], v.Offset()+i*v.Strides()[0]
		for h := range heads {
			to := (h*c.capacity + i) * dim
			keys, values := ks[ki+h*dim:][:dim], vs[vi+h*dim:][:dim]
			for j, x := range keys {
				y := values[j]
				if math.Float32bits(x)&0x7f800000 == 0x7f800000 || math.Float32bits(y)&0x7f800000 == 0x7f800000 {
					c.lastInvalid = i + 1
				}
				c.k[to+j], c.v[to+j] = float64(x), float64(y)
			}
		}
	}
	c.rows = rows
	return true
}
