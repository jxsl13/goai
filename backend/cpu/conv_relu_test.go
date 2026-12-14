package cpu_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestConv2DReLUExact(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	fused, ok := cpu.(interface {
		Conv2DReLU(*backend.Context, []*tensor.Tensor, backend.ConvAttrs) (*tensor.Tensor, bool, error)
	})
	if !ok {
		t.Fatal("CPU has no fused convolution")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			values := make([]float64, 2*2*7*9)
			for i := range values {
				values[i] = float64(i%13-6) / 4
			}
			values[0], values[1] = math.NaN(), math.Copysign(0, -1)
			x := tensor.FromFloat64(tensor.Shape{2, 2, 7, 9}, values).Cast(dtype)
			weights := make([]float64, 8*2*3*3)
			for i := range weights {
				weights[i] = float64(i%9-4) / 8
			}
			w := tensor.FromFloat64(tensor.Shape{8, 2, 3, 3}, weights).Cast(dtype)
			bias := tensor.FromFloat64(tensor.Shape{8}, []float64{-2, 1, 0, .5, -1, 2, 0, -3}).Cast(dtype)
			attrs := backend.ConvAttrs{Stride: 2, Pad: 1}
			for _, in := range [][]*tensor.Tensor{{x, w}, {x, w, bias}} {
				conv, err := backend.Execute(ctx, backend.OpConv2D, in, attrs)
				if err != nil {
					t.Fatal(err)
				}
				want, err := backend.Execute(ctx, backend.OpReLU, conv, nil)
				if err != nil {
					t.Fatal(err)
				}
				got, used, err := fused.Conv2DReLU(ctx, in, attrs)
				if err != nil {
					t.Fatal(err)
				}
				if !used {
					t.Fatal("eager CPU context did not select fusion")
				}
				out, used, err := fused.Conv2DReLU(ctx.WithOpBackend(backend.OpReLU, backend.Ref), in, attrs)
				if out != nil || used || err != nil {
					t.Fatalf("fusion handled a routed context: used=%t err=%v", used, err)
				}
				data := got.Cast(tensor.F64).Storage().F64()
				for i, v := range want[0].Cast(tensor.F64).Storage().F64() {
					if math.Float64bits(data[i]) != math.Float64bits(v) {
						t.Fatalf("value %d = %v, want %v", i, data[i], v)
					}
				}
			}
		})
	}
}
