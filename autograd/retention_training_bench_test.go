package autograd_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkRetentionTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, size := range [][3]int{{64, 32, 32}, {128, 64, 64}, {256, 64, 64}, {512, 64, 64}, {1024, 64, 128}, {2048, 32, 32}, {4096, 16, 16}, {513, 17, 29}, {1024, 8, 8}} {
		l, k, v := size[0], size[1], size[2]
		b.Run(fmt.Sprintf("%dx%dx%d", l, k, v), func(b *testing.B) {
			matrix := func(width, period int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{l, width})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i*71%period-period/2) / 512
				}
				return x
			}
			q, key, value, g := matrix(k, 251), matrix(k, 239), matrix(v, 233), matrix(v, 227)
			in := []*tensor.Tensor{q, key, value}
			b.ReportAllocs()
			for b.Loop() {
				tape := autograd.NewTapeOn(cpu)
				y, err := nn.Retention(tape.Context(), q, key, value, 0.96875)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnceGrad(y, g, in); err != nil {
					b.Fatal(err)
				}
				for _, x := range in {
					if tape.Grad(x) == nil {
						b.Fatal("missing retention gradient")
					}
				}
			}
		})
	}
}
