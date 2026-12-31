package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkDeltaTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, size := range [][3]int{{8, 8, 8}, {64, 32, 32}, {128, 32, 64}, {256, 64, 64}, {512, 8, 8}} {
		l, k, v := size[0], size[1], size[2]
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, gated := range []bool{false, true} {
				b.Run(fmt.Sprintf("%dx%dx%d-%s-%t", l, k, v, dt, gated), func(b *testing.B) {
					matrix := func(width, period, shift int) *tensor.Tensor {
						x := tensor.New(dt, tensor.Shape{l, width})
						for i := range x.Numel() {
							x.SetF64(float64(i*71%period+shift)/256, i/width, i%width)
						}
						return x
					}
					in := []*tensor.Tensor{matrix(k, 251, -125), matrix(k, 239, -119), matrix(v, 233, -116), matrix(1, 113, 96)}
					if gated {
						in = append(in, matrix(1, 13, 244))
					}
					seed := matrix(v, 227, -113)
					b.ReportAllocs()
					for b.Loop() {
						tape := autograd.NewTapeOn(cpu)
						var y *tensor.Tensor
						var err error
						if gated {
							y, err = nn.GatedDeltaNet(tape.Context(), in[0], in[1], in[2], in[4], in[3])
						} else {
							y, err = nn.DeltaNet(tape.Context(), in[0], in[1], in[2], in[3])
						}
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnceGrad(y, seed, in); err != nil {
							b.Fatal(err)
						}
						for _, x := range in {
							if tape.Grad(x) == nil {
								b.Fatal("missing delta gradient")
							}
						}
					}
				})
			}
		}
	}
}
