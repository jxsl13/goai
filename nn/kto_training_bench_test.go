package nn_test

import (
	"fmt"
	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
	"testing"
)

func BenchmarkKTOTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, n := range []int{32, 512, 4096, 65536} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			b.Run(fmt.Sprintf("kto-%d-%s", n, dt), func(b *testing.B) {
				x, r, y := tensor.New(dt, tensor.Shape{n}), tensor.New(dt, tensor.Shape{n}), tensor.New(dt, tensor.Shape{n})
				for i := range n {
					x.SetF64(float64(i*71%251-384)/128, i)
					r.SetF64(float64(i*71%239-413)/128, i)
					y.SetF64(float64(i%2), i)
				}
				in := []*tensor.Tensor{x}
				b.ReportAllocs()
				for b.Loop() {
					tape := autograd.NewTapeOn(cpu)
					loss, err := nn.KTO(tape.Context(), x, r, y)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnce(loss, in); err != nil {
						b.Fatal(err)
					}
					if tape.Grad(x) == nil {
						b.Fatal("missing policy gradient")
					}
				}
			})
		}
	}
}
