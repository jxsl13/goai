package nlp

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/tensor"
)

func TestGPTProjectionBiasPreservesTapeIdentities(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	x := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{1, 2, 3, 4})
	w := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{2, 3, 4, 5})
	bias := tensor.FromFloat64(tensor.Shape{2}, []float64{10, 20})
	tape := autograd.NewTapeOn(cpu)
	product, err := exec1(tape.Context(), backend.OpMatMul, nil, x, w)
	if err != nil {
		t.Fatal(err)
	}
	out, err := gptProjectionBias(tape.Context(), product, bias, true)
	if err != nil {
		t.Fatal(err)
	}
	if out == product || out.Storage() != product.Storage() {
		t.Fatal("bias output must share storage and have a distinct tape identity")
	}
	if got := out.Storage().F64(); !slices.Equal(got, []float64{20, 33, 32, 49}) {
		t.Fatalf("biased output = %v", got)
	}
	residual, err := gptResidualAdd(tape.Context(), x, out, true)
	if err != nil {
		t.Fatal(err)
	}
	if residual == out || residual.Storage() != out.Storage() {
		t.Fatal("residual output must share projection storage with a distinct tape identity")
	}
	if got := residual.Storage().F64(); !slices.Equal(got, []float64{21, 35, 35, 53}) {
		t.Fatalf("residual output = %v", got)
	}
	if err := tape.BackwardOnce(residual, []*tensor.Tensor{x, w, bias}); err != nil {
		t.Fatal(err)
	}
	for _, entry := range []struct {
		param *tensor.Tensor
		want  []float64
	}{
		{x, []float64{6, 10, 6, 10}},
		{w, []float64{4, 4, 6, 6}},
		{bias, []float64{2, 2}},
	} {
		got := tape.Grad(entry.param)
		if got == nil || !slices.Equal(got.Storage().F64(), entry.want) {
			t.Fatalf("gradient = %v, want %v", got, entry.want)
		}
	}
}
