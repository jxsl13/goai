package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Default AdamW keeps FP64 moments for all four weight formats.
// Use a second disjoint gradient to exercise previously active rows.
func BenchmarkAdamEmbedding(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, tc := range []struct {
			rows, cols, active int
			alternate          bool
		}{
			{4096, 128, 128, false}, {32768, 256, 128, false}, {32768, 256, 128, true}, {4096, 128, 4096, false},
		} {
			name := fmt.Sprintf("%s-%dx%d-%d", dt, tc.rows, tc.cols, tc.active)
			if tc.alternate {
				name += "-alternate"
			}
			b.Run(name, func(b *testing.B) {
				shape := tensor.Shape{tc.rows, tc.cols}
				x := tensor.New(tensor.F32, shape)
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i%251-125) / 256
				}
				p := x.Cast(dt)
				gradient := func(offset int) *tensor.Tensor {
					g := tensor.New(dt, shape)
					for i := range tc.active {
						row := (i*127 + offset) % tc.rows
						for j := range tc.cols {
							g.SetF64(float64((i*tc.cols+j)%239-119)/1024, row, j)
						}
					}
					return g
				}
				g := gradient(0)
				other := g
				if tc.alternate {
					other = gradient(1)
				}
				opt := nn.NewAdamW([]*tensor.Tensor{p}, .001, .1)
				grad := func(*tensor.Tensor) *tensor.Tensor { g, other = other, g; return other }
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
