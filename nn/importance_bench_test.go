package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkGradientImportance(b *testing.B) {
	for _, tc := range []struct {
		dt                tensor.Dtype
		count, rows, cols int
		layout            string
	}{
		{tensor.F16, 1, 1024, 512, "dense"},
		{tensor.BF16, 1, 1024, 512, "dense"},
		{tensor.F32, 1, 1024, 512, "dense"},
		{tensor.F64, 1, 1024, 512, "dense"},
		{tensor.F32, 1, 4096, 16, "mixed"},
		{tensor.BF16, 1, 512, 512, "transpose"},
		{tensor.F64, 32, 128, 128, "dense"},
	} {
		samples := make([][]*tensor.Tensor, 8)
		for s := range samples {
			for i := range tc.count {
				dt := tc.dt
				if tc.layout == "mixed" && s%2 != 0 {
					dt = tensor.BF16
				}
				x := tensor.New(tensor.F32, tensor.Shape{tc.rows, tc.cols})
				for j := range x.Storage().F32() {
					x.Storage().F32()[j] = float32((j+s*11+i)%251-125) / 256
				}
				g := x.Cast(dt)
				if tc.layout == "transpose" {
					var err error
					g, err = g.Transpose(0, 1)
					if err != nil {
						b.Fatal(err)
					}
				}
				samples[s] = append(samples[s], g)
			}
		}
		for _, kind := range []string{"Fisher", "MAS"} {
			fn := nn.EWCFisher
			if kind == "MAS" {
				fn = nn.MASImportance
			}
			name := fmt.Sprintf("%s-%s-%dx%dx%d-%s", kind, tc.dt, tc.count, tc.rows, tc.cols, tc.layout)
			b.Run(name, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := fn(samples); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
