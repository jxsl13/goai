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

// Use dense gradient storage like the embedding scatter. Rotating rows
// exercise stale momentum on earlier batches, even after gradients vanish.
func BenchmarkAdamWEmbedding(b *testing.B) {
	for _, tc := range []struct {
		rows, cols, active int
		rotate             bool
	}{
		{4096, 128, 128, false}, {32768, 256, 128, false}, {32768, 256, 128, true},
		{32768, 256, 2048, false}, {32768, 256, 32768, false},
	} {
		name := fmt.Sprintf("%dx%d-%d", tc.rows, tc.cols, tc.active)
		if tc.rotate {
			name += "-rotate"
		}
		b.Run(name, func(b *testing.B) {
			p := tensor.New(tensor.F32, tensor.Shape{tc.rows, tc.cols})
			w := p.Storage().F32()
			for j := range w {
				w[j] = float32(j%251-125) / 256
			}
			g := tensor.New(tensor.F32, p.Shape())
			d := g.Storage().F32()
			opt := nn.NewAdamWF32([]*tensor.Tensor{p}, .001, .1)
			grad := func(*tensor.Tensor) *tensor.Tensor { return g }
			fill := func(offset int) {
				for i := range tc.active {
					row := (i*127 + offset) % tc.rows
					for j := range tc.cols {
						d[row*tc.cols+j] = float32((i*tc.cols+j)%239-119) / 1024
					}
				}
			}
			fill(0)
			if err := opt.Step(grad); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			t := 0
			for b.Loop() {
				if tc.rotate {
					for i := range tc.active {
						row := (i*127 + t) % tc.rows
						clear(d[row*tc.cols:][:tc.cols])
					}
					t++
					fill(t)
				}
				if err := opt.Step(grad); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
