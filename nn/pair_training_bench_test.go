package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkPairTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, n := range []int{32, 512, 4096, 65536} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, kind := range []string{"dpo", "ipo", "cpo", "simpo", "orpo"} {
				b.Run(fmt.Sprintf("%s-%d-%s", kind, n, dt), func(b *testing.B) {
					vector := func(period, shift int) *tensor.Tensor {
						x := tensor.New(dt, tensor.Shape{n})
						for i := range n {
							x.SetF64(float64(i*71%period+shift)/128, i)
						}
						return x
					}
					w, l, rw, rl := vector(251, -384), vector(227, -397), vector(239, -413), vector(197, -400)
					inputs := []*tensor.Tensor{w, l}
					b.ReportAllocs()
					for b.Loop() {
						tape := autograd.NewTapeOn(cpu)
						ctx := tape.Context()
						var loss *tensor.Tensor
						var err error
						switch kind {
						case "dpo":
							loss, err = nn.DPO(ctx, w, l, rw, rl)
						case "ipo":
							loss, err = nn.IPO(ctx, w, l, rw, rl)
						case "cpo":
							loss, err = nn.CPO(ctx, w, l)
						case "simpo":
							loss, err = nn.SimPO(ctx, w, l)
						case "orpo":
							loss, err = nn.ORPO(ctx, w, l)
						}
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnce(loss, inputs); err != nil {
							b.Fatal(err)
						}
						if tape.Grad(w) == nil || tape.Grad(l) == nil {
							b.Fatal("missing policy gradient")
						}
					}
				})
			}
		}
	}
}
