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

func BenchmarkHalfTraining(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, shape := range []tensor.Shape{{4096, 16}, {1024, 512}} {
			x := tensor.New(tensor.F32, shape)
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%251-125) / 256
			}
			p, q := x.Cast(dt), tensor.Full(dt, shape, .75)
			bias := tensor.Full(dt, tensor.Shape{shape[1]}, .75)
			for _, kind := range []string{"Mul", "Add", "Bias", "Dropout", "Backward", "Residual"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", kind, dt, shape[0], shape[1]), func(b *testing.B) {
					ctx := backend.NewContext()
					d := nn.NewDropout(.1, 42)
					dp := nn.NewDropPath(.1, 42)
					op := backend.OpMul
					inputs := []*tensor.Tensor{p, q}
					if kind == "Add" || kind == "Bias" {
						op = backend.OpAdd
					}
					if kind == "Bias" {
						inputs[1] = bias
					}
					b.ReportAllocs()
					for b.Loop() {
						switch kind {
						case "Dropout":
							if _, err := d.Forward(ctx, p); err != nil {
								b.Fatal(err)
							}
						case "Backward", "Residual":
							tape := autograd.NewTape()
							var y *tensor.Tensor
							var err error
							if kind == "Residual" {
								y, err = dp.Forward(tape.Context(), p)
								if err == nil {
									z, e := backend.Execute(tape.Context(), backend.OpAdd, []*tensor.Tensor{p, y}, nil)
									if e != nil {
										b.Fatal(e)
									}
									y = z[0]
								}
							} else {
								y, err = d.Forward(tape.Context(), p)
							}
							if err != nil {
								b.Fatal(err)
							}
							if err := tape.Backward(y); err != nil {
								b.Fatal(err)
							}
							if tape.Grad(p) == nil {
								b.Fatal("missing input gradient")
							}
						default:
							if _, err := backend.Execute(ctx, op, inputs, nil); err != nil {
								b.Fatal(err)
							}
						}
					}
				})
			}
		}
	}
}
