package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkChannelProduct(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, shape := range []tensor.Shape{{4096, 16}, {1024, 512}, {512, 2048}} {
			x := tensor.New(tensor.F32, shape)
			seed := tensor.New(tensor.F32, shape)
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%251-125) / 256
				seed.Storage().F32()[i] = float32(i%113-56) / 64
			}
			p, g := x.Cast(dt), seed.Cast(dt)
			weight := tensor.Full(dt, tensor.Shape{shape[1]}, .75)
			for _, kind := range []string{"Scale", "Both", "Unit"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", kind, dt, shape[0], shape[1]), func(b *testing.B) {
					inputs := []*tensor.Tensor{weight}
					if kind == "Both" {
						inputs = []*tensor.Tensor{p, weight}
					}
					b.ReportAllocs()
					for b.Loop() {
						tape := autograd.NewTape()
						z, err := backend.Execute(tape.Context(), backend.OpMul, []*tensor.Tensor{p, weight}, nil)
						if err != nil {
							b.Fatal(err)
						}
						if kind == "Unit" {
							err = tape.BackwardOnce(z[0], inputs)
						} else {
							err = tape.BackwardOnceGrad(z[0], g, inputs)
						}
						if err != nil {
							b.Fatal(err)
						}
						if tape.Grad(weight) == nil {
							b.Fatal("missing channel gradient")
						}
					}
				})
			}
		}
	}
}
