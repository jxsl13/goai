package nlp

import (
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// sumRoutedExperts evaluates each selected SwiGLU on all input rows. A zero
// token weight still participates in the product when another token selected
// the expert, preserving the dense mixture's exceptional-value behavior.
func sumRoutedExperts(ctx *backend.Context, x, weights *tensor.Tensor, experts []*nn.SwiGLU, selected []bool) (*tensor.Tensor, error) {
	if ctx == nil {
		ctx = backend.NewContext()
	}
	host := x.Dtype() == tensor.F64 && ctx.Backend.Name() == backend.CPU &&
		hostmoe.Select(ctx, x, len(selected)) != nil
	var sum *tensor.Tensor
	for id, used := range selected {
		if !used {
			continue
		}
		out, err := experts[id].Forward(ctx, x)
		if err != nil {
			return nil, err
		}
		host = host && out.Dtype() == tensor.F64 && out.IsContiguous() && out.Shape().Equal(x.Shape())
		sum, err = addWeightedExpert(ctx, sum, out, weights, id, host)
		if err != nil {
			return nil, err
		}
	}
	return sum, nil
}

// The eager CPU path scales the expert's private output and reuses the first
// term as the sum. ExecuteInto uses the CPU's usual addition kernel, including
// its NaN payload selection when both operands are NaNs.
func addWeightedExpert(ctx *backend.Context, sum, out, weights *tensor.Tensor, id int, host bool) (*tensor.Tensor, error) {
	if host && scaleExpertRows(out, weights, id) {
		if sum == nil {
			return out.Contiguous(), nil
		}
		err := backend.ExecuteInto(ctx, backend.OpAdd, []*tensor.Tensor{sum, out}, []*tensor.Tensor{sum}, nil)
		return sum, err
	}
	col, err := weights.Slice(1, id, id+1)
	if err != nil {
		return nil, err
	}
	term, err := exec1(ctx, backend.OpMul, nil, out, col.Contiguous())
	if err != nil || sum == nil {
		return term, err
	}
	return exec1(ctx, backend.OpAdd, nil, sum, term)
}

func scaleExpertRows(out, weights *tensor.Tensor, id int) bool {
	ws := weights.Storage().F64()
	experts := weights.Shape()[1]
	// When the weight and an output are both NaNs the original multiply
	// kernel determines the payload. Check before modifying any output.
	for i := id; i < len(ws); i += experts {
		if math.IsNaN(ws[i]) {
			return false
		}
	}
	values := out.Storage().F64()[out.Offset():][:out.Numel()]
	rows, width := out.Shape()[0], out.Shape()[1]
	for t := range rows {
		w := ws[t*experts+id]
		row := values[t*width:][:width]
		for j := range row {
			row[j] *= w
		}
	}
	return true
}
