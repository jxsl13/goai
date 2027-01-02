package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkTrainingTIES(b *testing.B) {
	for _, tc := range []struct {
		dt                tensor.Dtype
		count, rows, cols int
		layout            string
	}{
		{tensor.F16, 1, 1024, 512, "dense"},
		{tensor.BF16, 1, 1024, 512, "dense"},
		{tensor.F32, 1, 1024, 512, "dense"},
		{tensor.F64, 1, 1024, 512, "dense"},
		{tensor.F32, 1, 4096, 16, "adapter"},
		{tensor.BF16, 1, 512, 512, "transpose"},
		{tensor.F64, 32, 128, 128, "dense"},
	} {
		for _, density := range []int{20, 100} {
			name := fmt.Sprintf("%s-%dx%dx%d-%s-%d", tc.dt, tc.count, tc.rows, tc.cols, tc.layout, density)
			b.Run(name, func(b *testing.B) {
				params := make([][]*tensor.Tensor, 5)
				for m := range params {
					for k := range tc.count {
						x := tensor.New(tensor.F64, tensor.Shape{tc.rows, tc.cols})
						for j := range x.Storage().F64() {
							i := int64(k*tc.rows*tc.cols + j)
							v := float64((i*73)%251-125) / 256
							if m > 0 {
								r := (i*1103515245 + int64(m)*1234567) & 0x7fffffff
								r = (r ^ (r >> 11)) * 48271 & 0x7fffffff
								v += float64(r-(1<<30)) / (1 << 35)
							}
							x.Storage().F64()[j] = v
						}
						p := x.Cast(tc.dt)
						if tc.layout == "transpose" {
							var err error
							p, err = p.Transpose(0, 1)
							if err != nil {
								b.Fatal(err)
							}
						}
						params[m] = append(params[m], p)
					}
				}
				b.ReportAllocs()
				for b.Loop() {
					if _, err := nn.TIESMerge(params[0], params[1:], float64(density)/100, .9); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
