package nlp

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestWeightedExpertMatchesOps(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	nan := math.Float64frombits(0x7ff8000000000034)
	minusZero := math.Copysign(0, -1)
	weights := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{1, 1 + 0x1p-27, 0, 0})
	values := [][]float64{{-1, minusZero, nan, 3, math.Inf(1), 4}, {1 - 0x1p-27, minusZero, math.Float64frombits(0x7ff8000000000056), nan, 1, 1}}
	t.Run("exceptional", func(t *testing.T) { checkExpertSum(t, ctx, weights, values) })
	t.Run("NaN weight", func(t *testing.T) {
		weighted := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{1, nan, 0, 1})
		checkExpertSum(t, ctx, weighted, values)
	})
	t.Run("finite", func(t *testing.T) {
		values := [][]float64{{-1, minusZero, 3, 5, 6, 8}, {1 - 0x1p-27, minusZero, 1, 2, 4, 8}}
		checkExpertSum(t, ctx, weights, values)
	})
}

func checkExpertSum(t *testing.T, ctx *backend.Context, weights *tensor.Tensor, values [][]float64) {
	t.Helper()
	var sum, want *tensor.Tensor
	for id, vs := range values {
		base := tensor.FromFloat64(tensor.Shape{3, 3}, append([]float64{9, 9, 9}, vs...))
		out, err := base.Slice(0, 1, 3)
		if err != nil {
			t.Fatal(err)
		}
		col, err := weights.Slice(1, id, id+1)
		if err != nil {
			t.Fatal(err)
		}
		term, err := exec1(ctx, backend.OpMul, nil, out, col.Contiguous())
		if err != nil {
			t.Fatal(err)
		}
		if want == nil {
			want = term
		} else {
			want, err = exec1(ctx, backend.OpAdd, nil, want, term)
			if err != nil {
				t.Fatal(err)
			}
		}
		sum, err = addWeightedExpert(ctx, sum, out, weights, id, true)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 2 {
			for j := range 3 {
				g, w := math.Float64bits(sum.AtF64(i, j)), math.Float64bits(want.AtF64(i, j))
				if g != w {
					t.Fatalf("expert %d [%d,%d] got %x want %x", id, i, j, g, w)
				}
			}
		}
	}
}

type mixtureRecorder map[backend.Op]int

func (r mixtureRecorder) Record(op backend.Op, _, _ []*tensor.Tensor, _ backend.Attrs) { r[op]++ }

func TestRoutedExpertSumEagerAndRecorded(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	x := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{1, -0.5, 2, -1, -0.25, 4})
	weights := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{0.25, 0, 0.5, 0, 0, 1.5})
	experts := []*nn.SwiGLU{nn.NewSwiGLU(tensor.F64, 3, 7, 1), nil, nn.NewSwiGLU(tensor.F64, 3, 7, 2)}
	selected := []bool{true, false, true}
	ops := mixtureRecorder{}
	ref, err := sumRoutedExperts(ctx.WithRecorder(ops), x, weights, experts, selected)
	if err != nil {
		t.Fatal(err)
	}
	// Each expert multiplies its activation and its mixture weight.
	if ops[backend.OpMul] != 4 || ops[backend.OpAdd] != 1 {
		t.Fatalf("recorded operations %v", ops)
	}
	for _, c := range []*backend.Context{ctx, ctx.WithOpBackend(backend.OpMul, backend.CPU)} {
		got, err := sumRoutedExperts(c, x, weights, experts, selected)
		if err != nil {
			t.Fatal(err)
		}
		for i := range got.Numel() {
			if math.Float64bits(got.Storage().F64()[i]) != math.Float64bits(ref.Storage().F64()[i]) {
				t.Fatalf("element %d differs from recorded mixture", i)
			}
		}
	}
}
