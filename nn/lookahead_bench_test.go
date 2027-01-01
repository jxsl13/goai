package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Separate initial slow-weight capture and synchronization from a full
// default Lookahead period with five AdamW steps and one synchronization.
func BenchmarkLookaheadPrecision(b *testing.B) {
	for _, name := range []string{"init", "sync", "cycle"} {
		for _, tc := range []struct {
			p, g       tensor.Dtype
			rows, cols int
		}{
			{tensor.F32, tensor.BF16, 4096, 16},
			{tensor.F16, tensor.F16, 1024, 1024},
			{tensor.BF16, tensor.BF16, 1024, 1024},
			{tensor.F32, tensor.F32, 1024, 1024},
			{tensor.F64, tensor.F64, 1024, 1024},
		} {
			b.Run(fmt.Sprintf("%s-%s-%s-%dx%d", name, tc.p, tc.g, tc.rows, tc.cols), func(b *testing.B) {
				shape := tensor.Shape{tc.rows, tc.cols}
				p, g := tensor.New(tc.p, shape), tensor.New(tc.g, shape)
				for i := range p.Numel() {
					p.SetF64(float64(i%251-125)/256, i/tc.cols, i%tc.cols)
					g.SetF64(float64(i%239-119)/1024, i/tc.cols, i%tc.cols)
				}
				params := []*tensor.Tensor{p}
				grad := func(*tensor.Tensor) *tensor.Tensor { return g }
				var base nn.Optimizer = nn.NewSGD(nil, 0, 0)
				b.ReportAllocs()
				if name == "init" {
					for b.Loop() {
						nn.NewLookahead(base, params)
					}
					return
				}
				period := 1
				if name == "cycle" {
					base = nn.NewAdamW(params, 1.0/1024, .01)
					period = 5
				}
				opt := nn.NewLookahead(base, params, nn.WithLookaheadK(period))
				if name == "sync" {
					for i := range p.Numel() {
						p.SetF64(-.25, i/tc.cols, i%tc.cols)
					}
				}
				step := func() {
					for range period {
						if err := opt.Step(grad); err != nil {
							b.Fatal(err)
						}
					}
				}
				step()
				for b.Loop() {
					step()
				}
			})
		}
	}
}
