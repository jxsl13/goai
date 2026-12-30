package nn

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// BenchmarkAPOLLOTraining includes projection regeneration, the moment
// updates, the norm-growth limiter and the full weight update.
func BenchmarkAPOLLOTraining(b *testing.B) {
	for _, shape := range []tensor.Shape{{256, 4096}, {4096, 256}} {
		for _, rank := range []int{1, 16, 128} {
			b.Run(fmt.Sprintf("%dx%d/r%d", shape[0], shape[1], rank), func(b *testing.B) {
				p, g := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
				pv, gv := p.Storage().F32(), g.Storage().F32()
				for i := range pv {
					pv[i] = float32(i%251-125) / 256
					gv[i] = float32(i%239-119) / 1024
				}
				mode := WithAPOLLORank(rank)
				if rank == 1 {
					mode = WithAPOLLOMini()
				}
				opt := NewAPOLLO([]*tensor.Tensor{p}, 1e-3, 42, mode)
				grad := func(*tensor.Tensor) *tensor.Tensor { return g }
				if err := opt.Step(grad); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					if err := opt.Step(grad); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
