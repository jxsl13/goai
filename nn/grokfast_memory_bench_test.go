package nn_test

import (
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
	"testing"
)

func BenchmarkGrokfastMAWindow(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.BF16, tensor.F32, tensor.F64} {
		b.Run(dt.String(), func(b *testing.B) {
			ps := []*tensor.Tensor{tensor.New(dt, tensor.Shape{4096, 16})}
			base := nn.NewSGD(ps, .001, 0)
			b.ReportAllocs()
			for b.Loop() {
				nn.NewGrokfastMA(base, ps)
			}
		})
	}
}
