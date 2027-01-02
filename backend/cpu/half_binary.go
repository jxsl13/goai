package cpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

type halfBinary struct {
	dtype tensor.Dtype
	mul   bool
}

func halfInput(t *tensor.Tensor) []uint16 {
	if !t.IsContiguous() {
		t = t.Contiguous()
	}
	return t.Storage().U16()[t.Offset():][:t.Numel()]
}

func (op halfBinary) run(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	if len(in) != 2 {
		return nil, fmt.Errorf("cpu: binary op wants 2 inputs, got %d", len(in))
	}
	a, b := in[0], in[1]
	if a.Dtype() != op.dtype || b.Dtype() != op.dtype {
		return nil, fmt.Errorf("cpu: expected two %v inputs, got %v and %v", op.dtype, a.Dtype(), b.Dtype())
	}
	shape, err := binaryShape(a, b)
	if err != nil {
		return nil, err
	}
	out := tensor.NewOn(ctx.Device(), op.dtype, shape)
	op.write(out, a, b)
	return []*tensor.Tensor{out}, nil
}

func (op halfBinary) write(out, a, b *tensor.Tensor) {
	shape := out.Shape()
	dst := out.Storage().U16()[:out.Numel()]
	if len(dst) == 0 {
		return
	}
	if !a.Shape().Equal(b.Shape()) {
		full, small, swap := a, b, false
		if b.Shape().Equal(shape) {
			full, small, swap = b, a, true
		}
		if full.Shape().Equal(shape) {
			if period, ok := suffixPeriod(small.Shape(), shape); ok {
				x, s := halfInput(full), halfInput(small)
				if !swap && op.channelRows(dst, x, s, period) {
					return
				}
				bcastSuffixApply(op.apply, dst, x, s, period, swap)
				return
			}
			if block, ok := prefixBlock(small.Shape(), shape); ok {
				bcastBlockApply(op.apply, dst, halfInput(full), halfInput(small), block, swap)
				return
			}
		}
		a, b = broadcastContig(a, shape), broadcastContig(b, shape)
	}
	x, y := halfInput(a), halfInput(b)
	parallel(len(dst), func(lo, hi int) { op.apply(dst[lo:hi], x[lo:hi], y[lo:hi]) })
}

// Both formats widen exactly to FP32. Multiplication and addition
// round to FP32 before half storage, matching the reference conversion.
func (op halfBinary) apply(dst, a, b []uint16) {
	done := op.vector(dst, a, b)
	if done == len(dst) {
		return
	}
	op.tiles(dst[done:], a[done:], b[done:])
}

func (op halfBinary) tiles(dst, a, b []uint16) {
	const tile = 1024
	var left, right [tile]float32
	for i := 0; i < len(dst); i += tile {
		end := min(len(dst), i+tile)
		x, y := left[:end-i], right[:end-i]
		if op.dtype == tensor.F16 {
			half.WidenF16Words(x, a[i:end])
			half.WidenF16Words(y, b[i:end])
		} else {
			half.WidenBF16Words(x, a[i:end])
			half.WidenBF16Words(y, b[i:end])
		}
		// Widen both operands before arithmetic to quiet signaling NaNs
		// in the same order as the reference accessors.
		if op.mul {
			for j, v := range x {
				x[j] = float32(float64(v) * float64(y[j]))
			}
		} else {
			for j, v := range x {
				x[j] = float32(float64(v) + float64(y[j]))
			}
		}
		if op.dtype == tensor.F16 {
			half.NarrowF16Words(dst[i:end], x)
		} else {
			half.NarrowBF16Words(dst[i:end], x)
		}
	}
}
