package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkDivisionTraining(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, size := range [][2]int{{32, 64}, {256, 64}, {1024, 256}} {
		rows, width := size[0], size[1]
		for _, axis := range []string{"row", "feature"} {
			b.Run(fmt.Sprintf("%dx%d-%s", rows, width, axis), func(b *testing.B) {
				matrix := func(r, c, shift int) *tensor.Tensor {
					x := tensor.New(tensor.F32, tensor.Shape{r, c})
					for i := range x.Numel() {
						x.Storage().F32()[i] = float32(i*71%251+shift) / 256
					}
					return x
				}
				r, c := rows, 1
				if axis == "feature" {
					r, c = 1, width
				}
				in := []*tensor.Tensor{matrix(rows, width, -125), matrix(r, c, 256)}
				seed := matrix(rows, width, -119)
				b.ReportAllocs()
				for b.Loop() {
					tape := autograd.NewTapeOn(cpu)
					y, err := backend.Execute(tape.Context(), backend.OpDiv, in, nil)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y[0], seed, in); err != nil {
						b.Fatal(err)
					}
					for _, x := range in {
						if tape.Grad(x) == nil {
							b.Fatal("missing division gradient")
						}
					}
				}
			})
		}
	}
}
