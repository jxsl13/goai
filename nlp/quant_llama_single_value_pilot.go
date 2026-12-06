package nlp

import (
	"math"
	"os"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

var pilotSingleTokenValue = os.Getenv("GOAI_SINGLE_TOKEN_VALUE_PILOT") == "1"

// This evidence-only path measures known-finite checkpoint fixtures.
func pilotQuantSingleTokenValue(ctx *backend.Context, b *QuantBlock, input *tensor.Tensor, heads, kvHeads int) (*tensor.Tensor, error) {
	v, err := b.Wv.Forward(ctx, input)
	if err != nil {
		return nil, err
	}
	v, err = addBiasIf(ctx, v, b.Bv)
	if err != nil {
		return nil, err
	}
	src := v.Storage().F32()[:v.Numel()]
	for _, x := range src {
		bits := math.Float32bits(x)
		if bits == 1<<31 || bits&0x7f800000 == 0x7f800000 {
			return nil, nil
		}
	}
	if heads == kvHeads {
		return v, nil
	}
	dim := len(src) / kvHeads
	rep := heads / kvHeads
	out := tensor.New(tensor.F32, tensor.Shape{1, heads * dim})
	dst := out.Storage().F32()
	for h := range heads {
		copy(dst[h*dim:][:dim], src[(h/rep)*dim:][:dim])
	}
	return out, nil
}
