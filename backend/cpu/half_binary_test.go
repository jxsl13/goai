package cpu_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestHalfBinary(t *testing.T) {
	cpu := cpuBackend(t)
	ref := backend.Reference()
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, op := range []backend.Op{backend.OpAdd, backend.OpMul} {
			fast, ok := cpu.Kernel(op, dt)
			if !ok {
				t.Fatalf("missing CPU %v %v", op, dt)
			}
			slow, ok := ref.Kernel(op, dt)
			if !ok {
				t.Fatalf("missing ref %v %v", op, dt)
			}
			ctx := backend.NewContext()
			check := func(x, y *tensor.Tensor) {
				t.Helper()
				for _, pair := range [][]*tensor.Tensor{{x, y}, {y, x}} {
					got, err := fast(ctx, pair, nil)
					if err != nil {
						t.Fatal(err)
					}
					want, err := slow(ctx, pair, nil)
					if err != nil {
						t.Fatal(err)
					}
					if got[0].Dtype() != dt || !got[0].Shape().Equal(want[0].Shape()) {
						t.Fatal("output layout mismatch")
					}
					for i := range got[0].Numel() {
						a, b := got[0].Storage().U16()[i], want[0].Storage().U16()[i]
						if a != b {
							t.Fatalf("%v %v %v %v element %d got %04x want %04x", op, dt, x.Shape(), y.Shape(), i, a, b)
						}
					}
				}
			}
			raw := tensor.New(dt, tensor.Shape{65538})
			x, err := raw.Slice(0, 1, 65537)
			if err != nil {
				t.Fatal(err)
			}
			y := tensor.New(dt, x.Shape())
			for i := range x.Numel() {
				raw.Storage().U16()[i+1] = uint16(i)
				y.Storage().U16()[i] = uint16(i*4433 + 29)
			}
			check(x, y)
			for _, sh := range [][2]tensor.Shape{
				{{}, {1, 33}}, {{7, 17}, {7, 1}}, {{4, 5201}, {4, 1}}, {{2, 1, 19}, {1, 9, 1}},
				{{513, 517}, {517}}, {{5, 0, 3}, {3}}, {{257, 513}, {257, 513}}, {{1}, {1}},
			} {
				check(tensor.Randn(dt, 11, sh[0]), tensor.Randn(dt, 22, sh[1]))
			}
			view, err := tensor.Randn(dt, 77, tensor.Shape{39, 67}).Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			check(view, tensor.Randn(dt, 65, view.Shape()))
			if _, err := fast(ctx, []*tensor.Tensor{x}, nil); err == nil {
				t.Fatal("arity")
			}
			if _, err := fast(ctx, []*tensor.Tensor{x, tensor.New(tensor.F32, x.Shape())}, nil); err == nil {
				t.Fatal("mixed dtypes")
			}
			if _, err := fast(ctx, []*tensor.Tensor{x, view}, nil); err == nil {
				t.Fatal("bad shapes")
			}
		}
	}
}
