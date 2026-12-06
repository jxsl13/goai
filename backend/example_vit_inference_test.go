package backend_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type exampleViTInference struct{}

func (exampleViTInference) Forward(*tensor.Tensor) (*tensor.Tensor, error) {
	return tensor.New(tensor.F32, tensor.Shape{1, 2}), nil
}

func (exampleViTInference) Close() error { return nil }

func ExampleViTInferenceSession() {
	var session backend.ViTInferenceSession = exampleViTInference{}
	defer session.Close()
	logits, err := session.Forward(tensor.New(tensor.F32, tensor.Shape{1, 4}))
	if err != nil {
		panic(err)
	}
	fmt.Println(logits.Shape())
	// Output: (1, 2)
}
