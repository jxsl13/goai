package hostmoe

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/tensor"
)

// Combine scatters routed expert rows into token order. Each flat gate
// index addresses a [token,expert] entry in the normalized weight matrix.
func Combine(in []*tensor.Tensor) ([]*tensor.Tensor, error) {
	return combine(in, nil)
}

// CombineGrad returns the weight and expert gradients. Indices are frozen.
func CombineGrad(in []*tensor.Tensor, g *tensor.Tensor) ([]*tensor.Tensor, error) {
	if g == nil {
		return nil, fmt.Errorf("routed combine: missing cotangent")
	}
	return combine(in, g)
}

func combine(in []*tensor.Tensor, g *tensor.Tensor) ([]*tensor.Tensor, error) {
	if len(in) < 3 || in[0] == nil || in[1] == nil || in[2] == nil || in[0].Ndim() != 2 || in[1].Ndim() != 1 || in[2].Ndim() != 2 {
		return nil, fmt.Errorf("routed combine: expected weights, flat indices and expert matrices")
	}
	weights, ids := in[0], in[1]
	rows, experts, width := weights.Shape()[0], weights.Shape()[1], in[2].Shape()[1]
	if experts == 0 || ids.Dtype() != tensor.F64 {
		return nil, fmt.Errorf("routed combine: expected experts and FP64 indices")
	}
	remaining := ids.Numel()
	for _, part := range in[2:] {
		if part == nil || part.Dtype() != weights.Dtype() || part.Ndim() != 2 || part.Shape()[1] != width || part.Shape()[0] > remaining {
			return nil, fmt.Errorf("routed combine: incompatible expert matrix")
		}
		remaining -= part.Shape()[0]
	}
	if remaining != 0 {
		return nil, fmt.Errorf("routed combine: number of indices differs from routed rows")
	}
	if g != nil && (g.Dtype() != weights.Dtype() || !g.Shape().Equal(tensor.Shape{rows, width})) {
		return nil, fmt.Errorf("routed combine: incompatible cotangent")
	}
	indices := ids.Contiguous().Storage().F64()[:ids.Numel()]
	for _, v := range indices {
		if !(v >= 0 && v < float64(weights.Numel())) || math.Trunc(v) != v {
			return nil, fmt.Errorf("routed combine: invalid gate index %v", v)
		}
	}
	switch weights.Dtype() {
	case tensor.F32:
		return combineRows(in, g, indices, rows, experts, width, (*tensor.Storage).F32), nil
	case tensor.F64:
		return combineRows(in, g, indices, rows, experts, width, (*tensor.Storage).F64), nil
	}
	return nil, fmt.Errorf("routed combine: unsupported weights dtype")
}

func combineRows[T float32 | float64](in []*tensor.Tensor, g *tensor.Tensor, ids []float64, rows, experts, width int, data func(*tensor.Storage) []T) []*tensor.Tensor {
	w := data(in[0].Contiguous().Storage())
	dt := in[0].Dtype()
	var out []*tensor.Tensor
	var y, dw, dy []T
	if g == nil {
		out = []*tensor.Tensor{tensor.New(dt, tensor.Shape{rows, width})}
		y = data(out[0].Storage())
	} else {
		out = make([]*tensor.Tensor, len(in))
		out[0] = tensor.New(dt, in[0].Shape())
		dw = data(out[0].Storage())
		dy = data(g.Contiguous().Storage())
	}
	for k, part := range in[2:] {
		x := data(part.Contiguous().Storage())
		var dx []T
		if g != nil {
			out[k+2] = tensor.New(dt, part.Shape())
			dx = data(out[k+2].Storage())
		}
		n := part.Shape()[0]
		for i, id := range ids[:n] {
			gate := int(id)
			token := gate / experts
			weight := w[gate]
			row := x[i*width:][:width]
			if g == nil {
				dst := y[token*width:][:width]
				for j, v := range row {
					dst[j] += T(v * weight)
				}
				continue
			}
			up := dy[token*width:][:width]
			dst := dx[i*width:][:width]
			var dot T
			// Match OpMul's store before each broadcast reduction or scatter.
			for j, v := range up {
				dst[j] = v * weight
				dot += T(v * row[j])
			}
			dw[gate] += dot
		}
		ids = ids[n:]
	}
	return out
}
