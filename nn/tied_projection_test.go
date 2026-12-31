package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleTiedProjection() {
	hidden := tensor.FromFloat32(tensor.Shape{1, 2}, []float32{2, 3})
	table := tensor.FromFloat32(tensor.Shape{3, 2}, []float32{1, 0, 0, 1, 1, 1})
	logits, err := nn.TiedProjection(backend.NewContext(), hidden, table)
	if err != nil {
		panic(err)
	}
	fmt.Println(logits.Storage().F32())
	// Output: [2 3 5]
}

func TestTiedProjection(t *testing.T) {
	for _, name := range []backend.Name{backend.Ref, backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			t.Run(fmt.Sprintf("%v/%v", name, dt), func(t *testing.T) { checkTiedProjection(t, be, dt) })
		}
	}
}

func checkTiedProjection(t *testing.T, be backend.Backend, dt tensor.Dtype) {
	const rows, d, vocab = 7, 19, 67
	// Padded inputs with a nonzero offset. The small dyadic fixture
	// has exactly representable products and sums in both dtypes.
	matrix := func(r, c int) *tensor.Tensor {
		x := tensor.New(dt, tensor.Shape{r, c + 2})
		for i := range x.Numel() {
			x.SetF64(float64(i%31-15)/32, i/(c+2), i%(c+2))
		}
		view, err := x.Slice(1, 1, c+1)
		if err != nil {
			t.Fatal(err)
		}
		return view
	}
	x, table, g := matrix(rows, d), matrix(vocab, d), matrix(rows, vocab)
	run := func(composite bool, params []*tensor.Tensor) []*tensor.Tensor {
		tape := autograd.NewTapeOn(be)
		ctx := tape.Context()
		if composite {
			ctx = ctx.WithOpBackend(backend.OpMatMul, be.Name())
		}
		y, err := nn.TiedProjection(ctx, x, table)
		if err != nil {
			t.Fatal(err)
		}
		if (composite && tape.Len() != 2) || (!composite && tape.Len() != 1) {
			t.Fatalf("composite=%t tape length %d", composite, tape.Len())
		}
		if params == nil {
			err = tape.BackwardGrad(y, g)
		} else {
			err = tape.BackwardOnceGrad(y, g, params)
		}
		if err != nil {
			t.Fatal(err)
		}
		return []*tensor.Tensor{y, tape.Grad(x), tape.Grad(table)}
	}
	for _, params := range [][]*tensor.Tensor{nil, {}, {x}, {table}, {x, table}} {
		want, got := run(true, params), run(false, params)
		for k, a := range want {
			b := got[k]
			if a == nil || b == nil {
				if a != b {
					t.Fatal("gradient presence differs")
				}
				continue
			}
			if !a.Shape().Equal(b.Shape()) {
				t.Fatal("shape mismatch")
			}
			for i := range a.Numel() {
				idx := tensor.Unravel(i, a.Shape())
				if math.Float64bits(a.AtF64(idx...)) != math.Float64bits(b.AtF64(idx...)) {
					t.Fatalf("value %d %v got %g want %g", k, idx, b.AtF64(idx...), a.AtF64(idx...))
				}
			}
		}
	}
}

func TestTiedProjectionInputErrors(t *testing.T) {
	a := tensor.Ones(tensor.F32, tensor.Shape{2, 3})
	for _, b := range []*tensor.Tensor{tensor.Ones(tensor.F32, tensor.Shape{4}), tensor.Ones(tensor.F32, tensor.Shape{3, 2}), tensor.Ones(tensor.F64, tensor.Shape{2, 3})} {
		if _, err := nn.TiedProjection(nil, a, b); err == nil {
			t.Fatalf("accepted table %v %v", b.Dtype(), b.Shape())
		}
	}
}
