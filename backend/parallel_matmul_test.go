package backend

import (
	"errors"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

type parallelMatMulTestBackend struct{ name Name }

func (b *parallelMatMulTestBackend) Name() Name            { return b.name }
func (*parallelMatMulTestBackend) Device() tensor.Device   { return tensor.CPU() }
func (*parallelMatMulTestBackend) Synchronize() error      { return nil }
func (*parallelMatMulTestBackend) ParallelMatMul(int) bool { return true }

func (*parallelMatMulTestBackend) Kernel(op Op, dtype tensor.Dtype) (Kernel, bool) {
	if op != OpMatMul || dtype != tensor.F32 {
		return nil, false
	}
	return func(_ *Context, in []*tensor.Tensor, _ Attrs) ([]*tensor.Tensor, error) {
		value := in[1].Storage().F32()[0]
		if value < 0 {
			return nil, errors.New("invalid test weight")
		}
		out := tensor.New(tensor.F32, tensor.Shape{1, in[1].Shape()[1]})
		out.Storage().F32()[0] = value
		return []*tensor.Tensor{out}, nil
	}, true
}

func TestTryParallelMatMulPreservesRoutingAndOutputOrder(t *testing.T) {
	b := &parallelMatMulTestBackend{name: "parallel-matmul-test"}
	registerRouteBackends(t, b)
	ctx := NewContext().WithBackend(b)
	x := tensor.New(tensor.F32, tensor.Shape{1, 256})
	var weights [3]*tensor.Tensor
	for i := range weights {
		rows := tensor.New(tensor.F32, tensor.Shape{128, 256})
		rows.Storage().F32()[0] = float32(i + 1)
		w, err := rows.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		weights[i] = w
	}
	for _, serial := range []*Context{
		nil,
		ctx.WithRecorder(&countingRecorder{}),
		ctx.WithOpBackend(OpMatMul, Ref),
		ctx.WithOpBackend(OpSiLU, Ref),
		ctx.WithBackend(&parallelMatMulTestBackend{name: b.Name()}),
	} {
		if _, handled, err := TryParallelMatMul(serial, x, weights[:]...); handled || err != nil {
			t.Fatalf("serial context was handled: %v, %v", handled, err)
		}
	}
	same := ctx.WithOpBackend(OpMatMul, b.Name()).WithOpBackend(OpSiLU, b.Name())
	out, handled, err := TryParallelMatMul(same, x, weights[:]...)
	if !handled || err != nil {
		t.Fatalf("parallel context was declined: %v, %v", handled, err)
	}
	for i, w := range out {
		if value := w.Storage().F32()[0]; value != float32(i+1) {
			t.Fatalf("output %d = %g", i, value)
		}
	}

	weights[1].Storage().F32()[0] = -1
	out, handled, err = TryParallelMatMul(ctx, x, weights[:]...)
	if !handled || err == nil {
		t.Fatalf("expected a handled error, got %v, %v", handled, err)
	}
	if out != ([3]*tensor.Tensor{}) {
		t.Fatal("a failed projection published partial results")
	}
}
