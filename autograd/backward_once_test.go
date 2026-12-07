package autograd_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestBackwardOnceRetainsRequestedGradients(t *testing.T) {
	for _, name := range []string{"plain", "hooked"} {
		t.Run(name, func(t *testing.T) {
			tape := autograd.NewTape()
			ctx := tape.Context()
			x := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
			y := tensor.FromFloat64(tensor.Shape{1}, []float64{3})
			product := mustExec(t, ctx, backend.OpMul, x, y)
			segment, err := autograd.Checkpoint(tape, func(ctx *backend.Context, inputs []*tensor.Tensor) ([]*tensor.Tensor, error) {
				return backend.Execute(ctx, backend.OpMul, inputs, nil)
			}, product, y)
			if err != nil {
				t.Fatal(err)
			}
			loss := mustExec(t, ctx, backend.OpAdd, segment[0], product)
			wantX := 12.0
			if name == "hooked" {
				wantX *= 2
				tape.RegisterGradHook(x, func(grad *tensor.Tensor) *tensor.Tensor {
					if tape.Grad(segment[0]) == nil {
						t.Fatal("omitted gradient was pruned before the hook ran")
					}
					return tensor.Full(grad.Dtype(), grad.Shape(), 2*grad.AtF64(0))
				})
			}
			if err := tape.BackwardOnce(loss, []*tensor.Tensor{x, product}); err != nil {
				t.Fatal(err)
			}
			for _, entry := range []struct {
				value *tensor.Tensor
				want  float64
			}{{x, wantX}, {product, 4}} {
				if got := tape.Grad(entry.value); got == nil || got.AtF64(0) != entry.want {
					t.Fatalf("gradient = %v, want %g", got, entry.want)
				}
			}
			for _, omitted := range []*tensor.Tensor{y, segment[0], loss} {
				if tape.Grad(omitted) != nil {
					t.Fatal("unexpected gradient retained")
				}
			}
			if tape.Len() != 0 {
				t.Fatal("tape still holds consumed operations")
			}
		})
	}
}

func TestBackwardOnceTracksRepeatedTensorOutputs(t *testing.T) {
	tape := autograd.NewTape()
	ctx := tape.Context()
	x := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
	y := tensor.FromFloat64(tensor.Shape{1}, []float64{3})
	product := mustExec(t, ctx, backend.OpMul, x, y)
	// A custom recorder can reuse the same tensor pointer for an output.
	// Add's VJP only needs the gradient, independent of the forward values.
	tape.Record(backend.OpAdd, []*tensor.Tensor{product, y}, []*tensor.Tensor{product}, nil)
	if err := tape.Backward(product); err != nil {
		t.Fatal(err)
	}
	want := tape.Grad(x).AtF64(0)
	if err := tape.BackwardOnce(product, []*tensor.Tensor{x}); err != nil {
		t.Fatal(err)
	}
	if got := tape.Grad(x); got == nil || got.AtF64(0) != want {
		t.Fatalf("gradient after reuse = %v, want %g", got, want)
	}
}

func TestBackwardOnceGradUsesCotangent(t *testing.T) {
	tape := autograd.NewTape()
	x := tensor.FromFloat64(tensor.Shape{2}, []float64{2, 5})
	y := tensor.FromFloat64(tensor.Shape{2}, []float64{3, 7})
	out := mustExec(t, tape.Context(), backend.OpMul, x, y)
	if err := tape.BackwardOnceGrad(out, tensor.Full(tensor.F64, tensor.Shape{1}, 2), []*tensor.Tensor{x}); err == nil {
		t.Fatal("accepted a mismatched cotangent")
	}
	cotangent := tensor.FromFloat64(tensor.Shape{2}, []float64{-2, 0.5})
	if err := tape.BackwardOnceGrad(out, cotangent, []*tensor.Tensor{x}); err != nil {
		t.Fatal(err)
	}
	g := tape.Grad(x)
	if tape.Len() != 0 || tape.Grad(y) != nil || tape.Grad(out) != nil ||
		g == nil || g.AtF64(0) != -6 || g.AtF64(1) != 3.5 {
		t.Fatalf("unexpected retained gradients: %v", g)
	}
}
