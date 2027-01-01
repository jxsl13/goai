package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkMuonPrecision(b *testing.B) { benchmarkMuonShapes(b, false) }
func BenchmarkMuonWorkspace(b *testing.B) { benchmarkMuonShapes(b, true) }

func benchmarkMuonShapes(b *testing.B, construction bool) {
	for _, tc := range []struct {
		p, g       tensor.Dtype
		rows, cols int
		transpose  bool
	}{
		{tensor.F32, tensor.BF16, 4096, 16, false},
		{tensor.BF16, tensor.BF16, 16, 4096, false},
		{tensor.F16, tensor.F16, 4096, 16, false},
		{tensor.F32, tensor.F32, 16, 4096, true},
		{tensor.F64, tensor.F64, 31, 513, false},
		{tensor.F32, tensor.F32, 128, 128, false},
		{tensor.BF16, tensor.BF16, 128, 1024, false},
		{tensor.F32, tensor.F32, 1024, 128, false},
		{tensor.F32, tensor.F32, 256, 256, false},
		{tensor.F32, tensor.F32, 64, 512, false},
		{tensor.F32, tensor.F32, 256, 1024, false},
		{tensor.F32, tensor.F32, 512, 512, false},
		{tensor.F32, tensor.F32, 1024, 1024, false},
	} {
		suffix := ""
		if tc.transpose {
			suffix = "-transpose"
		}
		b.Run(fmt.Sprintf("muon-%s-%s-%dx%d%s", tc.p, tc.g, tc.rows, tc.cols, suffix), func(b *testing.B) {
			shape := tensor.Shape{tc.rows, tc.cols}
			p := tensor.New(tc.p, shape)
			params := []*tensor.Tensor{p}
			b.ReportAllocs()
			if construction {
				for b.Loop() {
					nn.NewMuon(params, .02)
				}
				return
			}
			g := tensor.New(tc.g, shape)
			if tc.transpose {
				g = mustTransposedViewBench(b, tc.g, shape)
			}
			for i := range p.Numel() {
				p.SetF64(float64(i%251-125)/256, i/tc.cols, i%tc.cols)
				g.SetF64(float64(i%239-119)/1024, i/tc.cols, i%tc.cols)
			}
			opt := nn.NewMuon(params, .02, nn.WithMuonWeightDecay(.01))
			grad := func(*tensor.Tensor) *tensor.Tensor { return g }
			if err := opt.Step(grad); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if err := opt.Step(grad); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func mustTransposedViewBench(b *testing.B, dt tensor.Dtype, shape tensor.Shape) *tensor.Tensor {
	x, err := tensor.New(dt, tensor.Shape{shape[1], shape[0]}).Transpose(0, 1)
	if err != nil {
		b.Fatal(err)
	}
	return x
}
