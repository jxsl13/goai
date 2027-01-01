package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkClipMatrix(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, tc := range []struct {
			rows, cols int
			transpose  bool
		}{{4096, 16, true}, {1024, 512, true}, {1024, 512, false}} {
			layout := "dense"
			if tc.transpose {
				layout = "transpose"
			}
			b.Run(fmt.Sprintf("%s-%dx%d-%s", dt, tc.rows, tc.cols, layout), func(b *testing.B) {
				x := tensor.New(tensor.F32, tensor.Shape{tc.rows, tc.cols})
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32(i%239-119) / 1024
				}
				g := x.Cast(dt)
				if tc.transpose {
					var err error
					g, err = g.Transpose(0, 1)
					if err != nil {
						b.Fatal(err)
					}
				}
				p := tensor.New(dt, g.Shape())
				params := []*tensor.Tensor{p}
				grad := func(*tensor.Tensor) *tensor.Tensor { return g }
				b.ReportAllocs()
				for b.Loop() {
					clip, _ := nn.ClipGradNorm(params, grad, 1)
					_ = clip(p)
				}
			})
		}
	}
}
