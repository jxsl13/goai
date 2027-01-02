package nlp

import (
	"fmt"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

const quantPromptRows = 32 // gguf.QMatMulDecodeRows limit

func quantPromptWidth(embedding *tensor.Tensor) int {
	if runtime.GOARCH == "arm64" && embedding != nil && embedding.Dtype() == tensor.F32 {
		return quantPromptRows
	}
	return 1
}

func validateDecodePositions(pos, rows, limit int) error {
	if pos >= 0 && pos < limit && rows <= limit-pos {
		return nil
	}
	if pos >= 0 && pos < limit {
		pos = limit
	} // report the first invalid position
	return fmt.Errorf("nlp: position %d outside context %d", pos, limit)
}

func embedDecodeRows(embedding *tensor.Tensor, tokens []int, dim, vocab int) (*tensor.Tensor, error) {
	for _, token := range tokens {
		if token < 0 || token >= vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, vocab)
		}
	}
	if len(tokens) == 1 {
		return embedRow(embedding, tokens[0], dim), nil
	}
	x := tensor.New(tensor.F32, tensor.Shape{len(tokens), dim})
	data := embedding.Contiguous().Storage().F32()
	for i, token := range tokens {
		copy(x.Storage().F32()[i*dim:], data[token*dim:][:dim])
	}
	return x, nil
}

// Batch only projections with the same reduction order as single-token
// decoding. In particular, ordinary multi-row Q8_0 uses different sums.
func projectDecodeRows(ctx *backend.Context, w *nn.QuantLinear, x *tensor.Tensor) (*tensor.Tensor, error) {
	rows := x.Shape()[0]
	if rows == 1 {
		return w.Forward(ctx, x)
	}
	if y, ok := gguf.QMatMulDecodeRows(x, w.Weight, w.QT, w.Out, w.In); ok {
		return y, nil
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, w.Out})
	for i := range rows {
		row, err := w.Forward(ctx, rowCopy(x, i))
		if err != nil {
			return nil, err
		}
		copy(out.Storage().F32()[i*w.Out:], row.Storage().F32()[row.Offset():][:w.Out])
	}
	return out, nil
}

func decodeProjectionBias(ctx *backend.Context, x *tensor.Tensor, w *nn.QuantLinear, bias *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := projectDecodeRows(ctx, w, x)
	if err != nil {
		return nil, err
	}
	return addBiasIf(ctx, y, bias)
}

func decodeGELURows(ctx *backend.Context, x *tensor.Tensor, up, down *nn.QuantLinear, upBias, downBias *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := decodeProjectionBias(ctx, x, up, upBias)
	if err != nil {
		return nil, err
	}
	h, err = exec1(ctx, backend.OpGELU, nil, h)
	if err != nil {
		return nil, err
	}
	return decodeProjectionBias(ctx, h, down, downBias)
}

// Keys and values for a whole tile have already been appended. Restrict
// each query to its own prefix while retaining single-query arithmetic.
func decodeAttentionRows(ctx *backend.Context, attr backend.AttnAttrs, q, k, v *tensor.Tensor) (*tensor.Tensor, error) {
	rows, width := q.Shape()[0], q.Shape()[1]
	if rows == 1 {
		return exec1(ctx, backend.OpMHA, attr, q, k, v)
	}
	out := tensor.NewOn(ctx.Device(), tensor.F32, q.Shape())
	start := k.Shape()[0] - rows
	var errs [quantPromptRows]error
	src := q.Contiguous().Storage().F32()
	parallel.Rows(rows, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			keys, err := k.Slice(0, 0, start+r+1)
			if err != nil {
				errs[r] = err
				return
			}
			values, err := v.Slice(0, 0, start+r+1)
			if err != nil {
				errs[r] = err
				return
			}
			query := tensor.WrapFloat32(tensor.Shape{1, width}, src[r*width:][:width:width])
			a, err := exec1(ctx, backend.OpMHA, attr, query, keys, values)
			if err != nil {
				errs[r] = err
				return
			}
			copy(out.Storage().F32()[r*width:], a.Storage().F32()[:width])
		}
	})
	for _, err := range errs[:rows] {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Reuse a tile of split-half rotation angles across heads and layers.
type decodeRotary struct {
	attrs  backend.RoPEAttrs
	dims   int
	angles []qwen35Angle
}

func newDecodeRotary(ctx *backend.Context, base float64, dims, pos, rows int) decodeRotary {
	r := decodeRotary{attrs: backend.RoPEAttrs{Base: base, PosOffset: pos}, dims: dims}
	if promptWorkspace(ctx) != nil && dims > 0 && dims%2 == 0 {
		rates, _ := backend.RoPEFreqs(dims, r.attrs)
		r.angles = ropeAngles(rates, pos, rows)
	}
	return r
}

// Only the prompt workspace owns private, disposable projections.
func (r decodeRotary) apply(ctx *backend.Context, x *tensor.Tensor, heads int) (*tensor.Tensor, error) {
	hd := x.Shape()[1] / heads
	if r.angles == nil || r.dims > hd || !x.IsContiguous() || x.Dtype() != tensor.F32 {
		return partialRoPE(ctx, x, heads, r.dims, r.attrs)
	}
	src := x.Storage().F32()[x.Offset():][:x.Numel()]
	for i := range x.Shape()[0] {
		angles := r.angles[i*(r.dims/2):][:r.dims/2]
		for h := range heads {
			rotateQwen35Head(src[(i*heads+h)*hd:][:hd], angles)
		}
	}
	return x, nil
}
