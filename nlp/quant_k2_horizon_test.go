package nlp

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestK2HorizonGroupedRMSNorm(t *testing.T) {
	const eps = 0.01
	x := tensor.WrapFloat32(tensor.Shape{2, 4}, []float32{2, 6, 1, 1, -3, 5, 2, -8})
	gain := []float32{0.5, 1.5, 2, -1}
	norm := &nn.RMSNorm{Gamma: tensor.WrapFloat32(tensor.Shape{4}, gain), Eps: eps}
	model := QuantLlama{RMSNormGroups: 2}
	pure := backend.NewContext()
	for _, scratch := range []*tensor.Tensor{nil, tensor.New(tensor.F32, x.Shape())} {
		got, err := model.normalize(pure, norm, x, scratch)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < x.Numel(); i++ {
			features := x.Storage().F32()
			a, b := float64(features[i/2*2]), float64(features[i/2*2+1])
			want := float64(features[i]*gain[i%4]) / math.Sqrt((a*a+b*b)/2+eps)
			if delta := math.Abs(float64(got.Storage().F32()[i]) - want); !(delta < 1e-6) {
				t.Fatalf("grouped output[%d]=%g, want %g", i, got.Storage().F32()[i], want)
			}
		}
	}
}
