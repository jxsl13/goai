package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkActivationTraining(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, n := range []int{2048, 8192, 262144, 1048576} {
		for _, op := range []backend.Op{backend.OpSiLU, backend.OpSigmoid, backend.OpSoftplus} {
			b.Run(fmt.Sprintf("%s-%d", op, n), func(b *testing.B) {
				x, seed := tensor.New(tensor.F32, tensor.Shape{n}), tensor.New(tensor.F32, tensor.Shape{n})
				for i := range n {
					x.Storage().F32()[i] = float32(i*71%239-119) / 32
					seed.Storage().F32()[i] = float32(i*31%197-98) / 128
				}
				inputs := []*tensor.Tensor{x}
				b.ReportAllocs()
				for b.Loop() {
					tape := autograd.NewTapeOn(cpu)
					y, err := backend.Execute(tape.Context(), op, inputs, nil)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y[0], seed, inputs); err != nil {
						b.Fatal(err)
					}
					if tape.Grad(x) == nil {
						b.Fatal("missing activation gradient")
					}
				}
			})
		}
	}
}
