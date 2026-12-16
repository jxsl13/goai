package vision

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

type visionEncoder struct {
	blocks     []visionBlock
	residentMu sync.Mutex
	resident   map[visionDevice]*visionWeights
}

// The projector holds its exclusive lock while releasing the encoder.
func (m *visionEncoder) close() error {
	var err error
	for _, weights := range m.resident {
		err = errors.Join(err, weights.close())
	}
	m.resident = nil
	return err
}

func (m *visionEncoder) forward(ctx *backend.Context, raw *gguf.RawFileHandle, x *tensor.Tensor, rotary []float32, heads, hidden int) (*tensor.Tensor, error) {
	if recorded, err := m.recordBlocks(ctx, raw, x, rotary, heads, hidden); err != nil || recorded {
		return x, err
	}
	for i, l := range m.blocks {
		var err error
		x, err = l.forward(ctx, x, rotary, heads)
		if err != nil {
			return nil, fmt.Errorf("vision: encoder block %d: %w", i, err)
		}
	}
	return x, nil
}

type visionBlock struct {
	attnNorm, ffnNorm *nn.LayerNorm
	// Qwen packs QKV in one projection. SigLIP uses three matrices.
	qkv, q, k, v  visionLinear
	out, up, down visionLinear
}

type visionLinear struct {
	name   string
	weight *nn.QuantLinear
	bias   *tensor.Tensor
}

func visionOp(ctx *backend.Context, op backend.Op, attrs backend.Attrs, in ...*tensor.Tensor) (*tensor.Tensor, error) {
	out, err := backend.Execute(ctx, op, in, attrs)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}

func (l visionLinear) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := l.weight.Forward(ctx, x)
	if err != nil || l.bias == nil {
		return y, err
	}
	return visionOp(ctx, backend.OpAdd, nil, y, l.bias)
}

func (l visionBlock) forward(ctx *backend.Context, x *tensor.Tensor, rotary []float32, heads int) (*tensor.Tensor, error) {
	h, err := l.attnNorm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	width := x.Shape()[1]
	var qkv [3]*tensor.Tensor
	if l.qkv.weight != nil {
		packed, err := l.qkv.forward(ctx, h)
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
		for i, proj := range [...]visionLinear{l.q, l.k, l.v} {
			if qkv[i], err = proj.forward(ctx, h); err != nil {
				return nil, err
			}
			qkv[i] = qkv[i].Contiguous()
		}
	}
	if rotary != nil {
		rotateQwenVision(qkv[0].Storage().F32(), qkv[1].Storage().F32(), rotary, heads, width/heads)
	}
	attn, err := visionOp(ctx, backend.OpMHA, backend.AttnAttrs{Heads: heads}, qkv[:]...)
	if err != nil {
		return nil, err
	}
	if attn, err = l.out.forward(ctx, attn); err != nil {
		return nil, err
	}
	if x, err = visionOp(ctx, backend.OpAdd, nil, x, attn); err != nil {
		return nil, err
	}
	if h, err = l.ffnNorm.Forward(ctx, x); err != nil {
		return nil, err
	}
	if h, err = l.up.forward(ctx, h); err != nil {
		return nil, err
	}
	h = h.Contiguous()
	visionGELU(h.Storage().F32())
	if h, err = l.down.forward(ctx, h); err != nil {
		return nil, err
	}
	return visionOp(ctx, backend.OpAdd, nil, x, h)
}

func visionGELU(values []float32) {
	// Each patch contributes thousands of independent activations.
	const chunk = 8192
	parallel.Rows((len(values)+chunk-1)/chunk, func(lo, hi int) {
		part := values[lo*chunk : min(hi*chunk, len(values))]
		for i, v := range part {
			x := float64(v)
			part[i] = float32(.5 * x * (1 + math.Tanh(.7978845608028654*x*(1+.044715*x*x))))
		}
	})
}
