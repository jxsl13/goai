package backend_test

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type exampleAdamWSession struct{}

func (exampleAdamWSession) Step(*tensor.Tensor, *tensor.Tensor) (*tensor.Tensor, error) {
	return tensor.FromFloat32(tensor.Shape{}, []float32{0}), nil
}

func (exampleAdamWSession) Sync([]*tensor.Tensor) error { return nil }
func (exampleAdamWSession) Close() error                { return nil }

// AdamWSession is the model-agnostic resident optimizer lifecycle.
func ExampleAdamWSession() {
	var session backend.AdamWSession = exampleAdamWSession{}
	loss, _ := session.Step(nil, nil)
	_ = session.Sync(nil)
	_ = session.Close()
	fmt.Println(loss.Numel())
	// Output: 1
}
