package cpu_test

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"testing"
)

func TestSiLUInto(t *testing.T) {
	cpu := cpuBackend(t)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, op := range []backend.Op{backend.OpSiLU, backend.OpSiLUBackward} {
			if _, ok := cpu.(backend.IntoBackend).IntoKernel(op, dt); !ok {
				t.Fatalf("missing %v/%v", op, dt)
			}
			for _, mode := range []string{"offset", "input", "gradient", "mixed", "transpose"} {
				raw := tensor.Randn(dt, 75, tensor.Shape{131, 513})
				out, err := raw.Slice(0, 0, 130)
				if err != nil {
					t.Fatal(err)
				}
				x, err := raw.Slice(0, 1, 131)
				if err != nil {
					t.Fatal(err)
				}
				g := tensor.Randn(dt, 76, out.Shape())
				switch mode {
				case "input":
					x = out
				case "gradient":
					g = out
				case "mixed":
					g = g.Cast(tensor.F16)
				case "transpose":
					x, err = tensor.Randn(dt, 78, tensor.Shape{513, 130}).Transpose(0, 1)
				}
				if err != nil {
					t.Fatal(err)
				}
				in := []*tensor.Tensor{x}
				if op == backend.OpSiLUBackward {
					in = append(in, g)
				}
				want := run(t, cpu, op, in...)
				guard := raw.AtF64(130, 0)
				if err := backend.ExecuteInto(ctx, op, in, []*tensor.Tensor{out}, nil); err != nil {
					t.Fatal(err)
				}
				assertEqualExact(t, out, want, mode)
				if raw.AtF64(130, 0) != guard {
					t.Fatal("destination overrun")
				}
			}
		}
	}
}
