package nn_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// ExampleUpsample2D doubles a 2×2 feature map with nearest-neighbour copies and
// with bilinear interpolation, the two U-Net decoder choices.
func ExampleUpsample2D() {
	x := tensor.FromFloat32(tensor.Shape{1, 1, 2, 2}, []float32{0, 1, 2, 3})
	for _, mode := range []backend.UpsampleMode{backend.UpsampleNearest, backend.UpsampleBilinear} {
		up := &nn.Upsample2D{Scale: 2, Mode: mode}
		y, _ := up.Forward(backend.NewContext(), x)
		fmt.Println(y.Storage().F32()[:4])
	}
	// Output:
	// [0 0 1 1]
	// [0 0.25 0.75 1]
}
