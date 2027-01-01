package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkAdamWF32Precision(b *testing.B) {
	for _, tc := range []struct{ count, rows, cols int }{
		{64, 1, 512}, {1, 4096, 16}, {16, 4096, 16}, {1, 513, 515}, {1, 1024, 1024}, {1, 4096, 1024},
	} {
		b.Run(fmt.Sprintf("%dx%dx%d", tc.count, tc.rows, tc.cols), func(b *testing.B) {
			ps := make([]*tensor.Tensor, tc.count)
			gs := make(map[*tensor.Tensor]*tensor.Tensor, tc.count)
			for i := range ps {
				p := tensor.New(tensor.F32, tensor.Shape{tc.rows, tc.cols})
				g := tensor.New(tensor.F32, p.Shape())
				w, d := p.Storage().F32(), g.Storage().F32()
				for j := range w {
					w[j] = float32((j+i)%251-125) / 256
					d[j] = float32((j+i)%239-119) / 1024
				}
				ps[i], gs[p] = p, g
			}
			opt := nn.NewAdamWF32(ps, .001, .1)
			grad := func(p *tensor.Tensor) *tensor.Tensor { return gs[p] }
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
