package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkTrainingSoup(b *testing.B) {
	for _, tc := range []struct {
		dt                         tensor.Dtype
		models, params, rows, cols int
		layout                     string
	}{
		{tensor.F16, 8, 1, 1024, 512, "dense"},
		{tensor.BF16, 8, 1, 1024, 512, "dense"},
		{tensor.F32, 8, 1, 1024, 512, "dense"},
		{tensor.F64, 8, 1, 1024, 512, "dense"},
		{tensor.BF16, 32, 1, 4096, 16, "adapter"},
		{tensor.F32, 8, 1, 512, 512, "transpose"},
		{tensor.F64, 8, 16, 128, 128, "dense"},
		{tensor.F32, 3, 1, 4096, 16, "adapter"},
	} {
		models := make([][]*tensor.Tensor, tc.models)
		scores := make([]float64, tc.models)
		for m := range models {
			scores[m] = float64(tc.models - m)
			for k := range tc.params {
				x := tensor.New(tensor.F32, tensor.Shape{tc.rows, tc.cols})
				for j := range x.Storage().F32() {
					x.Storage().F32()[j] = float32((j+m*13+k)%251-125) / 256
				}
				p := x.Cast(tc.dt)
				if tc.layout == "transpose" {
					var err error
					p, err = p.Transpose(0, 1)
					if err != nil {
						b.Fatal(err)
					}
				}
				models[m] = append(models[m], p)
			}
		}
		for _, kind := range []string{"uniform", "accept", "alternate"} {
			name := fmt.Sprintf("%s-%s-%d-%dx%dx%d-%s", kind, tc.dt, tc.models, tc.params, tc.rows, tc.cols, tc.layout)
			b.Run(name, func(b *testing.B) {
				calls := 0
				eval := func(_ []*tensor.Tensor) float64 {
					calls++
					if kind == "alternate" && calls%2 == 0 {
						return 0
					}
					return 1
				}
				b.ReportAllocs()
				for b.Loop() {
					calls = 0
					if kind == "uniform" {
						if _, err := nn.UniformSoup(models); err != nil {
							b.Fatal(err)
						}
					} else {
						if _, _, err := nn.GreedySoup(models, scores, eval); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}
