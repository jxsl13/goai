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

func BenchmarkChannelInto(b *testing.B) {
	ctx := backend.NewContext()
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
			mask := tensor.Full(dt, shape, .75)
			for _, kind := range []string{"Scale", "Mask", "Bias", "Train"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", kind, dt, shape[0], shape[1]), func(b *testing.B) {
					out := tensor.New(dt, shape)
					inputs, outputs := []*tensor.Tensor{p, weight}, []*tensor.Tensor{out}
					requested := []*tensor.Tensor{weight}
					op := backend.OpMul
					if kind == "Mask" {
						inputs[1] = mask
					}
					if kind == "Bias" {
						op = backend.OpAdd
					}
					b.ReportAllocs()
					for b.Loop() {
						if kind == "Train" {
							tape := autograd.NewTape()
							if err := backend.ExecuteInto(tape.Context(), op, inputs, outputs, nil); err != nil {
								b.Fatal(err)
							}
							if err := tape.BackwardOnceGrad(out, g, requested); err != nil {
								b.Fatal(err)
							}
							if tape.Grad(weight) == nil {
								b.Fatal("missing channel gradient")
							}
						} else if err := backend.ExecuteInto(ctx, op, inputs, outputs, nil); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
