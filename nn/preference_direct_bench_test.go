package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkPreferenceDirect(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, n := range []int{32, 512, 4096, 65536} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, kind := range []string{"dpo", "ipo", "cpo", "simpo", "orpo", "kto"} {
				b.Run(fmt.Sprintf("%s-%d-%s", kind, n, dt), func(b *testing.B) {
					vector := func(period, shift int) *tensor.Tensor {
						x := tensor.New(dt, tensor.Shape{n})
						for i := range n {
							x.SetF64(float64(i*71%period+shift)/128, i)
						}
						return x
					}
					w, l, rw, rl := vector(251, -384), vector(227, -397), vector(239, -413), vector(197, -400)
					labels := tensor.New(dt, tensor.Shape{n})
					for i := range n {
						labels.SetF64(float64(i%2), i)
					}
					ctx := backend.NewContext().WithBackend(cpu)
					b.ReportAllocs()
					for b.Loop() {
						var loss, dw, dl *tensor.Tensor
						var err error
						switch kind {
						case "kto":
							loss, dw, err = nn.KTOAndGrad(ctx, w, rw, labels)
						case "dpo":
							loss, dw, dl, err = nn.DPOAndGrads(ctx, w, l, rw, rl)
						case "ipo":
							loss, dw, dl, err = nn.IPOAndGrads(ctx, w, l, rw, rl)
						case "cpo":
							loss, dw, dl, err = nn.CPOAndGrads(ctx, w, l)
						case "simpo":
							loss, dw, dl, err = nn.SimPOAndGrads(ctx, w, l)
						case "orpo":
							loss, dw, dl, err = nn.ORPOAndGrads(ctx, w, l)
						}
						if err != nil {
							b.Fatal(err)
						}
						if loss == nil || dw == nil || (kind != "kto" && dl == nil) {
							b.Fatal("missing policy gradient")
						}
					}
				})
			}
		}
	}
}
