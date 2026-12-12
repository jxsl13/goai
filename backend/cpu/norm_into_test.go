package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestRMSNormIntoMatchesAllocatingKernel(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	attrs := backend.NormAttrs{Eps: 1e-5}
	const width = 131
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, destination := range []string{"separate", "input", "gamma"} {
			t.Run(dtype.String()+"/"+destination, func(t *testing.T) {
				shape := tensor.Shape{2, width}
				if destination == "gamma" {
					shape = tensor.Shape{width}
				}
				x := tensor.New(dtype, shape)
				gamma := tensor.New(dtype, tensor.Shape{width})
				writeX := f64set(x)
				for i := range x.Numel() {
					writeX(i, math.Sin(float64(i)/11))
				}
				for i := range width {
					gamma.SetF64(1+float64(i)/23, i)
				}
				out := tensor.New(dtype, shape)
				switch destination {
				case "input":
					out = x
				case "gamma":
					out = gamma
				}
				inputs := []*tensor.Tensor{x, gamma}
				want, err := backend.Execute(ctx, backend.OpRMSNorm, inputs, attrs)
				if err != nil {
					t.Fatal(err)
				}
				if err := backend.ExecuteInto(ctx, backend.OpRMSNorm, inputs, []*tensor.Tensor{out}, attrs); err != nil {
					t.Fatal(err)
				}
				readGot, readWant := f64at(out), f64at(want[0])
				for i := range out.Numel() {
					got, expected := math.Float64bits(readGot(i)), math.Float64bits(readWant(i))
					if got != expected {
						t.Fatalf("element %d = %016x, want %016x", i, got, expected)
					}
				}
			})
		}
	}
}
