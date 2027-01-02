package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkTrainingMask(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, tc := range []struct {
			rows, cols int
			rate       float64
		}{{4096, 16, .1}, {1024, 512, .1}, {1024, 512, .5}} {
			x := tensor.New(tensor.F32, tensor.Shape{tc.rows, tc.cols})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(i%251-125) / 256
			}
			p := x.Cast(dt)
			model := tensor.Ones(dt, p.Shape())
			for _, kind := range []string{"DARE", "Dropout", "Backward"} {
				// CPU Mul supports F32 and F64. DARE accepts all four formats.
				if dt.IsFloat16() && kind != "DARE" {
					continue
				}
				rate := tc.rate
				if kind == "DARE" {
					rate = 1 - rate
				}
				name := fmt.Sprintf("%s-%s-%dx%d-%.0f", kind, dt, tc.rows, tc.cols, rate*100)
				b.Run(name, func(b *testing.B) {
					ctx := backend.NewContext()
					d := nn.NewDropout(rate, 42)
					base, tuned := []*tensor.Tensor{p}, []*tensor.Tensor{model}
					b.ReportAllocs()
					for b.Loop() {
						switch kind {
						case "DARE":
							if _, err := nn.DARE(base, tuned, rate, 42); err != nil {
								b.Fatal(err)
							}
						case "Dropout":
							if _, err := d.Forward(ctx, p); err != nil {
								b.Fatal(err)
							}
						case "Backward":
							tape := autograd.NewTape()
							y, err := d.Forward(tape.Context(), p)
							if err != nil {
								b.Fatal(err)
							}
							if err := tape.Backward(y); err != nil {
								b.Fatal(err)
							}
							if tape.Grad(p) == nil {
								b.Fatal("missing input gradient")
							}
						}
					}
				})
			}
		}
	}
}
