package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkDoRATraining(b *testing.B) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, s := range [][3]int{{16, 1024, 8}, {64, 512, 16}, {128, 256, 8}} {
			m, d, r := s[0], s[1], s[2]
			matrix := func(h, w int) *tensor.Tensor {
				x := tensor.New(tensor.F32, tensor.Shape{h, w})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i%127-63) / 2048
				}
				return x
			}
			x := matrix(m, d)
			l, err := nn.NewDoRA(matrix(d, d), r, float64(2*r), 42)
			if err != nil {
				b.Fatal(err)
			}
			l.A, l.B = matrix(d, r), matrix(r, d)
			for _, dx := range []bool{false, true} {
				params := l.Params()
				if dx {
					params = append(params, x)
				}
				for _, impl := range []string{"tape", "reuse"} {
					b.Run(fmt.Sprintf("%v/%s/m%d-d%d-r%d-dx%t", name, impl, m, d, r, dx), func(b *testing.B) {
						var ws *nn.DoRAWorkspace
						if impl == "reuse" {
							ws, err = nn.NewDoRAWorkspace(be, l, m)
							if err != nil {
								b.Fatal(err)
							}
						}
						step := func() {
							if ws == nil {
								tape := autograd.NewTapeOn(be)
								y, err := l.Forward(tape.Context(), x)
								if err != nil {
									b.Fatal(err)
								}
								if err = tape.BackwardOnce(y, params); err != nil {
									b.Fatal(err)
								}
								return
							}
							if _, err := ws.Forward(x); err != nil {
								b.Fatal(err)
							}
							if _, _, _, _, err := ws.Backward(nil, dx); err != nil {
								b.Fatal(err)
							}
						}
						step()
						b.ReportAllocs()
						for b.Loop() {
							step()
						}
					})
				}
			}
		}
	}
}
