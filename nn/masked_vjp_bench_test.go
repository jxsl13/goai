package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkMaskedVJP(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, shape := range []tensor.Shape{{4096, 16}, {1024, 512}} {
			x := tensor.New(tensor.F32, shape)
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%251-125) / 256
			}
			p := x.Cast(dt)
			weight := tensor.Full(dt, tensor.Shape{shape[1]}, .75)
			for _, kind := range []string{"Frozen", "Scale", "Both", "Dropout", "Residual"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", kind, dt, shape[0], shape[1]), func(b *testing.B) {
					d := nn.NewDropout(.1, 42)
					dp := nn.NewDropPath(.1, 42)
					inputs := []*tensor.Tensor{p}
					if kind == "Scale" {
						inputs = []*tensor.Tensor{weight}
					} else if kind == "Both" {
						inputs = []*tensor.Tensor{p, weight}
					}
					b.ReportAllocs()
					for b.Loop() {
						tape := autograd.NewTape()
						ctx := tape.Context()
						var y *tensor.Tensor
						var err error
						switch kind {
						case "Dropout":
							y, err = d.Forward(ctx, p)
						case "Residual":
							y, err = dp.Forward(ctx, p)
							if err == nil {
								z, e := backend.Execute(ctx, backend.OpAdd, []*tensor.Tensor{p, y}, nil)
								if e != nil {
									b.Fatal(e)
								}
								y = z[0]
							}
						default:
							z, e := backend.Execute(ctx, backend.OpMul, []*tensor.Tensor{p, weight}, nil)
							if e != nil {
								b.Fatal(e)
							}
							y = z[0]
						}
						if err != nil {
							b.Fatal(err)
						}
						if err := tape.BackwardOnce(y, inputs); err != nil {
							b.Fatal(err)
						}
						for _, v := range inputs {
							if tape.Grad(v) == nil {
								b.Fatal("missing gradient")
							}
						}
					}
				})
			}
		}
	}
}
