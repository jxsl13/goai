package vision_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func ExampleViTInferenceSession() {
	model, err := vision.NewViT(1, 4, 2, 1, vision.WithViTPatch(2),
		vision.WithViTDim(4), vision.WithViTDepth(1), vision.WithViTHeads(1))
	if err != nil {
		panic(err)
	}
	session, err := model.NewInferenceSession(backend.NewContext(), 1)
	if err != nil {
		panic(err)
	}
	defer session.Close()
	logits, err := session.Forward(tensor.New(tensor.F32, tensor.Shape{1, 1, 4, 4}))
	if err != nil {
		panic(err)
	}
	fmt.Println(logits.Shape())
	// Output: (1, 2)
}
