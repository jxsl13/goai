// Package mmproj shares GGUF projector layers across image and speech encoders.
package mmproj

import (
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type Encoder struct {
	Blocks     []Block
	residentMu sync.Mutex
	resident   map[visionDevice]*visionWeights
}

// The projector holds its exclusive lock while releasing the encoder.
func (m *Encoder) Close() error {
	var err error
	for _, weights := range m.resident {
		err = errors.Join(err, weights.close())
	}
	m.resident = nil
	return err
}

func (m *Encoder) Forward(ctx *backend.Context, raw *gguf.RawFileHandle, x *tensor.Tensor, rotary []float32, heads, hidden int) (*tensor.Tensor, error) {
	if recorded, err := m.recordBlocks(ctx, raw, x, rotary, heads, hidden); err != nil || recorded {
		return x, err
	}
	for i, l := range m.Blocks {
		var err error
		x, err = l.Forward(ctx, x, rotary, heads)
		if err != nil {
			return nil, fmt.Errorf("mmproj: encoder block %d: %w", i, err)
		}
	}
	return x, nil
}

type Block struct {
	ExactGELU         bool
	AttnNorm, FFNNorm *nn.LayerNorm
	// Qwen packs QKV in one projection. SigLIP uses three matrices.
	QKV, Q, K, V  Linear
	Out, Up, Down Linear
}

type Linear struct {
	Name   string
	Weight *nn.QuantLinear
	Bias   *tensor.Tensor
}

func Op(ctx *backend.Context, op backend.Op, attrs backend.Attrs, in ...*tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, op, in, attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

func (l Linear) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := l.Weight.Forward(ctx, x)
	if err != nil || l.Bias == nil {
		return y, err
	}
	return Op(ctx, backend.OpAdd, nil, y, l.Bias)
}

func (l Block) Forward(ctx *backend.Context, x *tensor.Tensor, rotary []float32, heads int) (*tensor.Tensor, error) {
	h, err := l.AttnNorm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	width := x.Shape()[1]
	var qkv [3]*tensor.Tensor
	if l.QKV.Weight != nil {
		packed, err := l.QKV.Forward(ctx, h)
		if err != nil {
			return nil, err
		}
		for i := range qkv {
			view, err := packed.Slice(1, i*width, (i+1)*width)
			if err != nil {
				return nil, err
			}
			qkv[i] = view.Contiguous()
		}
	} else {
		for i, proj := range [...]Linear{l.Q, l.K, l.V} {
			if qkv[i], err = proj.Forward(ctx, h); err != nil {
				return nil, err
			}
			qkv[i] = qkv[i].Contiguous()
		}
	}
	if rotary != nil {
		rotateQwenVision(qkv[0].Storage().F32(), qkv[1].Storage().F32(), rotary, heads, width/heads)
	}
	attn, err := Op(ctx, backend.OpMHA, backend.AttnAttrs{Heads: heads}, qkv[:]...)
	if err != nil {
		return nil, err
	}
	if attn, err = l.Out.Forward(ctx, attn); err != nil {
		return nil, err
	}
	if x, err = Op(ctx, backend.OpAdd, nil, x, attn); err != nil {
		return nil, err
	}
	if h, err = l.FFNNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	if h, err = l.Up.Forward(ctx, h); err != nil {
		return nil, err
	}
	h = h.Contiguous()
	GELU(h.Storage().F32(), l.ExactGELU)
	if h, err = l.Down.Forward(ctx, h); err != nil {
		return nil, err
	}
	return Op(ctx, backend.OpAdd, nil, x, h)
}

func GELU(values []float32, exact bool) {
	// Each patch contributes thousands of independent activations.
	const chunk = 8192
	parallel.Rows((len(values)+chunk-1)/chunk, func(lo, hi int) {
		part := values[lo*chunk : min(hi*chunk, len(values))]
		for i, v := range part {
			x := float64(v)
			if exact {
				part[i] = float32(.5 * x * (1 + math.Erf(x/math.Sqrt2)))
			} else {
				part[i] = float32(.5 * x * (1 + math.Tanh(.7978845608028654*x*(1+.044715*x*x))))
			}
		}
	})
}

func rotateQwenVision(query, key, table []float32, heads, dim int) {
	half := dim / 2
	width := heads * dim
	for row := range len(table) / dim {
		angles := table[row*dim:][:dim]
		for h := range heads {
			off := row*width + h*dim
			q, k := query[off:][:dim], key[off:][:dim]
			for i := range half {
				cos, sin := angles[2*i], angles[2*i+1]
				qa, qb, ka, kb := q[i], q[i+half], k[i], k[i+half]
				q[i], q[i+half] = qa*cos-qb*sin, qa*sin+qb*cos
				k[i], k[i+half] = ka*cos-kb*sin, ka*sin+kb*cos
			}
		}
	}
}
