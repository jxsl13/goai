package nn_test

import (
	"fmt"
	"os"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkHalfGate(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, shape := range []tensor.Shape{{128, 16}, {128, 512}, {256, 2048}} {
			fixture := func(offset int) *tensor.Tensor {
				x := tensor.New(tensor.F32, shape)
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32((i*73+offset)%65521-32760) / 8192
				}
				return x.Cast(dt)
			}
			x, up, grad := fixture(0), fixture(10003), fixture(22211)
			for _, kind := range []string{"SiLU", "GELU", "SwiGLU", "GEGLU"} {
				b.Run(fmt.Sprintf("%s-%s-%dx%d", kind, dt, shape[0], shape[1]), func(b *testing.B) {
					op := backend.OpSiLU
					if kind == "GELU" || kind == "GEGLU" {
						op = backend.OpGELU
					}
					train := kind == "SwiGLU" || kind == "GEGLU"
					inputs := []*tensor.Tensor{x}
					requested := []*tensor.Tensor{x, up}
					eager := backend.NewContext()
					run := func() {
						ctx := eager
						var tape *autograd.Tape
						if train {
							tape = autograd.NewTape()
							ctx = tape.Context()
						}
						a, err := backend.Execute(ctx, op, inputs, nil)
						if err != nil {
							b.Fatal(err)
						}
						if train {
							y, err := backend.Execute(ctx, backend.OpMul, []*tensor.Tensor{a[0], up}, nil)
							if err != nil {
								b.Fatal(err)
							}
							if err := tape.BackwardOnceGrad(y[0], grad, requested); err != nil {
								b.Fatal(err)
							}
							if tape.Grad(x) == nil || tape.Grad(up) == nil {
								b.Fatal("missing gate gradient")
							}
						}
					}
					if os.Getenv("GOAI_BENCH_COLD") == "" {
						run()
					}
					b.ReportAllocs()
					for b.Loop() {
						run()
					}
				})
			}
		}
	}
}
