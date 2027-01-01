package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkSITraining(b *testing.B) {
	for _, tc := range []struct {
		pd, gd     tensor.Dtype
		rows, cols int
		trans      bool
	}{
		{tensor.F16, tensor.F16, 1024, 512, false},
		{tensor.BF16, tensor.BF16, 1024, 512, false},
		{tensor.F32, tensor.F32, 1024, 512, false},
		{tensor.F64, tensor.F64, 1024, 512, false},
		{tensor.F32, tensor.BF16, 1024, 512, true},
		{tensor.BF16, tensor.F32, 4096, 16, true},
		{tensor.F32, tensor.F32, 4096, 16, false},
	} {
		name := fmt.Sprintf("%s-%s-%dx%d", tc.pd, tc.gd, tc.rows, tc.cols)
		if tc.trans {
			name += "-transpose"
		}
		b.Run(name, func(b *testing.B) {
			fixture := func(dt tensor.Dtype, offset int, transpose bool) *tensor.Tensor {
				shape := tensor.Shape{tc.rows, tc.cols}
				if transpose {
					shape[0], shape[1] = shape[1], shape[0]
				}
				x := tensor.New(tensor.F32, shape)
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = float32((i+offset)%251-125) / 256
				}
				y := x.Cast(dt)
				if transpose {
					var err error
					y, err = y.Transpose(0, 1)
					if err != nil {
						b.Fatal(err)
					}
				}
				return y
			}
			p, q := fixture(tc.pd, 0, false), fixture(tc.pd, 1, false)
			grads := []*tensor.Tensor{fixture(tc.gd, 13, tc.trans)}
			b.Run("Step", func(b *testing.B) {
				s := nn.NewSI([]*tensor.Tensor{p})
				other := q
				b.ReportAllocs()
				for b.Loop() {
					s.Params[0], other = other, s.Params[0]
					if err := s.Accumulate(grads); err != nil {
						b.Fatal(err)
					}
				}
			})
			if tc.pd == tc.gd && tc.rows == 1024 {
				b.Run("Init", func(b *testing.B) {
					params := []*tensor.Tensor{p}
					b.ReportAllocs()
					for b.Loop() {
						_ = nn.NewSI(params)
					}
				})
				b.Run("Consolidate", func(b *testing.B) {
					s := nn.NewSI([]*tensor.Tensor{p})
					other := q
					b.ReportAllocs()
					for b.Loop() {
						s.Params[0], other = other, s.Params[0]
						s.Consolidate(.1)
					}
				})
			}
		})
	}
}
