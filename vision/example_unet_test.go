package vision_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

// ExampleUNet loads a segmentation-models-pytorch U-Net checkpoint and turns
// its logits into a binary mask. The fixture is a small random-weight model; a
// real one is, for example, TareHimself/comic-text-mask, whose inputs are RGB
// scaled to [0, 1] and normalized with the ImageNet mean and standard deviation.
func ExampleUNet() {
	u, err := vision.OpenUNet("testdata/unet_tiny.safetensors")
	if err != nil {
		panic(err)
	}
	x := tensor.New(tensor.F32, tensor.Shape{1, 3, 32, 32}) // a blank image
	logits, err := u.Forward(backend.NewContext(), x)
	if err != nil {
		panic(err)
	}
	fmt.Println("depth", u.Depth(), "classes", u.Classes(), "logits", logits.Shape())
	// Output: depth 3 classes 2 logits (1, 2, 32, 32)
}

// ExampleUNetOption keeps a float16 checkpoint's folded weights in float64.
func ExampleUNetOption() {
	u, err := vision.OpenUNet("testdata/unet_tiny.safetensors", vision.WithUNetDtype(tensor.F64))
	if err != nil {
		panic(err)
	}
	logits, err := u.Forward(backend.NewContext(), tensor.New(tensor.F64, tensor.Shape{1, 3, 8, 8}))
	if err != nil {
		panic(err)
	}
	fmt.Println(logits.Dtype())
	// Output: f64
}
