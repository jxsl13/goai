package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkAccumWindow times four microbatches, averaging and reset.
// Each microbatch has independent storage. The sparse case reads only
// the two active expert gradients from a bank of 32 parameters.
// The SGD cases also update FP32 master weights.
func BenchmarkAccumWindow(b *testing.B) {
	for _, tc := range []struct {
		dtype  tensor.Dtype
		width  int
		layout string
	}{
		{tensor.F32, 1024, "dense"}, {tensor.F64, 1024, "dense"},
		{tensor.F16, 1024, "dense"}, {tensor.BF16, 1024, "dense"},
		{tensor.F16, 1024, "sgd"}, {tensor.BF16, 1024, "sgd"},
		{tensor.F16, 128, "dense"}, {tensor.BF16, 128, "dense"},
		{tensor.F32, 512, "offset"}, {tensor.F32, 512, "transpose"},
		{tensor.BF16, 512, "transpose"}, {tensor.F32, 512, "sparse"},
	} {
		b.Run(fmt.Sprintf("%s-%d-%s", tc.dtype, tc.width, tc.layout), func(b *testing.B) {
			d := tc.width
			count, active := 1, 1
			if tc.layout == "sparse" {
				count, active = 32, 2
			}
			paramType := tc.dtype
			if tc.layout == "sgd" {
				paramType = tensor.F32
			}
			ps := make([]*tensor.Tensor, count)
			for i := range ps {
				ps[i] = tensor.New(paramType, tensor.Shape{d, d})
			}
			var batches [4]nn.GradFn
			for j := range batches {
				gs := make(map[*tensor.Tensor]*tensor.Tensor)
				for i, p := range ps[:active] {
					rows := d
					if tc.layout == "offset" {
						rows++
					}
					g := tensor.New(tc.dtype, tensor.Shape{rows, d})
					for k := range g.Numel() {
						g.SetF64(float64((k*17+j*31+i*7)%251-125)/1024, k/d, k%d)
					}
					var err error
					switch tc.layout {
					case "offset":
						g, err = g.Slice(0, 1, d+1)
					case "transpose":
						g, err = g.Transpose(0, 1)
					}
					if err != nil {
						b.Fatal(err)
					}
					gs[p] = g
				}
				batches[j] = func(p *tensor.Tensor) *tensor.Tensor { return gs[p] }
			}
			a := nn.NewGradAccumulator(ps)
			opt := nn.NewSGD(ps, 1.0/256, 0)
			run := func() {
				for _, batch := range batches {
					a.Add(batch)
				}
				mean := a.GradFn()
				if tc.layout == "sgd" {
					if err := opt.Step(mean); err != nil {
						b.Fatal(err)
					}
				} else {
					for _, p := range ps[:active] {
						if mean(p) == nil {
							b.Fatal("missing mean")
						}
					}
				}
				a.Reset()
			}
			run()
			b.ReportAllocs()
			for b.Loop() {
				run()
			}
		})
	}
}
