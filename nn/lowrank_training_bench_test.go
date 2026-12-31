package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkLowRankTraining includes the frozen projection and both adapter
// gradients. Include dX when upstream adapters also require gradients.
func BenchmarkLowRankTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	benchLowRankTraining(b, cpu, false)
}

func BenchmarkLowRankWorkspace(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	benchLowRankTraining(b, cpu, true)
}

func benchLowRankTraining(b *testing.B, cpu backend.Backend, reuse bool) {
	for _, tc := range [][3]int{{16, 1024, 8}, {64, 512, 16}, {128, 256, 8}, {32, 512, 32}} {
		m, d, r := tc[0], tc[1], tc[2]
		w := tensor.New(tensor.F32, tensor.Shape{d, d})
		x := tensor.New(tensor.F32, tensor.Shape{m, d})
		l, err := nn.NewLoRA(w, r, float64(2*r), 42)
		if err != nil {
			b.Fatal(err)
		}
		for _, v := range []*tensor.Tensor{w, x, l.A, l.B} {
			for i := range v.Storage().F32() {
				v.Storage().F32()[i] = float32(i%127-63) / 2048
			}
		}
		for _, dx := range []bool{false, true} {
			params := l.Params()
			if dx {
				params = append(params, x)
			}
			b.Run(fmt.Sprintf("m%d-d%d-r%d-dx%t", m, d, r, dx), func(b *testing.B) {
				b.ReportAllocs()
				if reuse {
					ws, err := nn.NewLoRAWorkspace(cpu, l, m)
					if err != nil {
						b.Fatal(err)
					}
					step := func() {
						if _, err := ws.Forward(x); err != nil {
							b.Fatal(err)
						}
						a, g, input, err := ws.Backward(nil, dx)
						if err != nil || a == nil || g == nil || dx != (input != nil) {
							b.Fatalf("invalid gradients: %v", err)
						}
					}
					step()
					for b.Loop() {
						step()
					}
					return
				}
				for b.Loop() {
					tape := autograd.NewTapeOn(cpu)
					y, err := l.Forward(tape.Context(), x)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnce(y, params); err != nil {
						b.Fatal(err)
					}
					for _, p := range params {
						if tape.Grad(p) == nil {
							b.Fatal("missing gradient")
						}
					}
				}
			})
		}
	}
}
