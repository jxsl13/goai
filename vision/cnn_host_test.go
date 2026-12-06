package vision_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

type cnnHostPlannerBackend struct {
	backend.Backend
	plans int
}

func (b *cnnHostPlannerBackend) CNNGraphHostBackend([]*tensor.Tensor) backend.Backend {
	b.plans++
	return b.Backend
}

func (*cnnHostPlannerBackend) CNNGraphF32([]*tensor.Tensor) ([]*tensor.Tensor, bool, error) {
	return nil, true, fmt.Errorf("unexpected CNN graph execution")
}

func TestCNNHostPlannerPreservesRoutingAndRecording(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	host := &cnnHostPlannerBackend{Backend: cpu}
	ctx := backend.NewContext().WithBackend(host)
	model, err := vision.NewCNN(1, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	images := tensor.Randn(tensor.F32, 1, tensor.Shape{1, 1, 8, 8})
	targets := tensor.New(tensor.F32, tensor.Shape{1})
	if _, err := model.Forward(ctx, images); err != nil {
		t.Fatal(err)
	}
	if _, grads, err := model.LossAndGrad(ctx, images, targets); err != nil || len(grads) != len(model.Params()) {
		t.Fatalf("planned CPU objective returned %d gradients, err %v", len(grads), err)
	}
	if host.plans != 2 {
		t.Fatalf("got %d routing decisions, want 2", host.plans)
	}

	routed := ctx.WithOpBackend(backend.OpConv2D, backend.CPU)
	if _, _, err := model.LossAndGrad(routed, images, targets); err != nil {
		t.Fatal(err)
	}
	tape := autograd.NewTapeOn(cpu)
	if _, err := model.Forward(ctx.WithRecorder(tape), images); err != nil {
		t.Fatal(err)
	}
	if host.plans != 2 || tape.Len() == 0 {
		t.Fatalf("routed and recorded execution changed the planner count or lost the tape")
	}
}
