package nn

import (
	"fmt"
	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"testing"
)

func BenchmarkL2Training(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, size := range [][2]int{{8, 64}, {256, 64}, {1024, 128}, {512, 1024}} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			rows, width := size[0], size[1]
			b.Run(fmt.Sprintf("%dx%d-%s", rows, width, dt), func(b *testing.B) {
				x := tensor.New(dt, tensor.Shape{rows, width})
				seed := tensor.New(dt, x.Shape())
				for i := range x.Numel() {
					x.SetF64(float64(i*71%251-125)/256, i/width, i%width)
					seed.SetF64(float64(i*71%227-113)/256, i/width, i%width)
				}
				b.ReportAllocs()
				for b.Loop() {
					tape := autograd.NewTapeOn(cpu)
					y, err := qkL2NormalizeLastAxis(tape.Context(), x, 1e-6)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y, seed, []*tensor.Tensor{x}); err != nil {
						b.Fatal(err)
					}
					if tape.Grad(x) == nil {
						b.Fatal("missing input gradient")
					}
				}
			})
		}
	}
}
