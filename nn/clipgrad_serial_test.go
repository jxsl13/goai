package nn_test

import (
	"testing"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// At 2^54 a float64 addition of one rounds back to 2^54. Summing the
// smaller tensor separately changes both the global norm and the decision
// to clip at this threshold.
func TestClipGradNormSerialParameterOrder(t *testing.T) {
	const large = 1 << 27
	for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32} {
		head := tensor.New(dtype, tensor.Shape{1})
		head.SetF64(large, 0)
		tail := tensor.Ones(dtype, tensor.Shape{64})
		grad := func(p *tensor.Tensor) *tensor.Tensor { return p }
		clipped, norm := nn.ClipGradNorm([]*tensor.Tensor{head, tail}, grad, large)
		if norm != large || clipped(tail) != tail {
			t.Fatalf("%v: norm %.17g, want %d and the original gradient", dtype, norm, large)
		}
	}
}
