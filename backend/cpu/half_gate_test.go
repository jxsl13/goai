package cpu_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func checkHalfGateWords(t *testing.T, op backend.Op, got, want *tensor.Tensor) {
	t.Helper()
	if got.Dtype() != want.Dtype() || !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%v layout", op)
	}
	for i := range got.Numel() {
		a, b := got.Storage().U16()[i], want.Storage().U16()[i]
		if a != b {
			t.Fatalf("%v %v %v at %d got %04x want %04x", op, got.Dtype(), got.Shape(), i, a, b)
		}
	}
}

func TestHalfGateCodes(t *testing.T) {
	cpu, ref := cpuBackend(t), backend.Reference()
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, op := range []backend.Op{backend.OpSiLU, backend.OpSiLUBackward, backend.OpGELU, backend.OpGELUBackward} {
			if _, ok := cpu.Kernel(op, dt); !ok {
				t.Fatalf("missing CPU %v %v", op, dt)
			}
			if _, ok := cpu.(backend.IntoBackend).IntoKernel(op, dt); !ok {
				t.Fatalf("missing destination %v %v", op, dt)
			}
			for _, n := range []int{1, 511, 512, 1025, 65536} {
				raw := tensor.New(dt, tensor.Shape{n + 1})
				x, err := raw.Slice(0, 1, n+1)
				if err != nil {
					t.Fatal(err)
				}
				g := tensor.New(dt, x.Shape())
				for i := range n {
					raw.Storage().U16()[i+1] = uint16(i)
					g.Storage().U16()[i] = uint16(4433*i + 29)
				}
				inputs := []*tensor.Tensor{x}
				if op == backend.OpSiLUBackward || op == backend.OpGELUBackward {
					// Exercise every table entry with finite gradients as well
					// as the permutation containing opposite-sign NaN pairs.
					finite := tensor.Full(dt, x.Shape(), .75)
					checkHalfGateWords(t, op, run(t, cpu, op, x, finite), run(t, ref, op, x, finite))
					inputs = append(inputs, g)
				}
				want := run(t, ref, op, inputs...)
				checkHalfGateWords(t, op, run(t, cpu, op, inputs...), want)
				out, err := raw.Slice(0, 0, n)
				if err != nil {
					t.Fatal(err)
				}
				if err := backend.ExecuteInto(ctx, op, inputs, []*tensor.Tensor{out}, nil); err != nil {
					t.Fatal(err)
				}
				checkHalfGateWords(t, op, out, want)
			}
		}
	}
}

func TestHalfGateGradients(t *testing.T) {
	cpu, ref := cpuBackend(t), backend.Reference()
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, op := range []backend.Op{backend.OpSiLU, backend.OpGELU} {
			x, err := tensor.Randn(dt, 21, tensor.Shape{67, 513}).Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			up := tensor.Randn(dt, 41, x.Shape())
			g := tensor.Randn(dt, 64, x.Shape())
			gate := func(be backend.Backend) []*tensor.Tensor {
				tape := autograd.NewTapeOn(be)
				ctx := tape.Context()
				a := tensor.New(dt, x.Shape())
				if err := backend.ExecuteInto(ctx, op, []*tensor.Tensor{x}, []*tensor.Tensor{a}, nil); err != nil {
					t.Fatal(err)
				}
				y, err := backend.Execute(ctx, backend.OpMul, []*tensor.Tensor{a, up}, nil)
				if err != nil {
					t.Fatal(err)
				}
				if err := tape.BackwardOnceGrad(y[0], g, []*tensor.Tensor{x, up}); err != nil {
					t.Fatal(err)
				}
				return []*tensor.Tensor{y[0], tape.Grad(x), tape.Grad(up)}
			}
			got, want := gate(cpu), gate(ref)
			for i := range got {
				checkHalfGateWords(t, op, got[i], want[i])
			}
			back := backend.OpSiLUBackward
			if op == backend.OpGELU {
				back = backend.OpGELUBackward
			}
			mixed := g.Cast(tensor.F32)
			checkHalfGateWords(t, back, run(t, cpu, back, x, mixed), run(t, ref, back, x, mixed))
		}
	}
}
