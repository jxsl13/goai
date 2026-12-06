//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

type vitForwardGraphCapability interface {
	ViTForwardF32([]*tensor.Tensor, backend.ViTLossAndGradAttrs) (*tensor.Tensor, bool, error)
}

type countingViTForwardGraphBackend struct {
	backend.Backend
	graph vitForwardGraphCapability
	runs  int
}

func (b *countingViTForwardGraphBackend) ViTForwardF32(in []*tensor.Tensor, attrs backend.ViTLossAndGradAttrs) (*tensor.Tensor, bool, error) {
	out, supported, err := b.graph.ViTForwardF32(in, attrs)
	if supported {
		b.runs++
	}
	return out, supported, err
}

func TestViTForwardGraphMetalParity(t *testing.T) {
	metal, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	graph := &countingViTForwardGraphBackend{
		Backend: metal,
		graph:   metal.(vitForwardGraphCapability),
	}
	model := newPreNormFFNViT(t)
	images, targets := preNormFFNViTInputs()
	ctx := backend.NewContext().WithBackend(graph)
	eager := ctx.WithOpBackend(backend.OpMatMul, backend.Metal)
	want, err := model.Forward(eager, images)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		got, err := model.Forward(ctx, images)
		if err != nil {
			t.Fatal(err)
		}
		closeViTLossGradF32(t, "forward logits", got, want)
		if i == 0 {
			training := backend.NewContext().WithBackend(metal)
			if _, _, err := model.LossAndGrad(training, images, targets); err != nil {
				t.Fatal(err)
			}
		}
	}
	tape := autograd.NewTapeOn(metal)
	if _, err := model.Forward(ctx.WithRecorder(tape), images); err != nil {
		t.Fatal(err)
	}
	if graph.runs != 2 || tape.Len() == 0 {
		t.Fatalf("got %d graph calls and %d tape nodes", graph.runs, tape.Len())
	}
}

func TestViTForwardGraphTwelveBlocks(t *testing.T) {
	metal, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	model, err := vision.NewViT(3, 64, 10, 7,
		vision.WithViTPatch(8), vision.WithViTDim(192), vision.WithViTDepth(12), vision.WithViTHeads(3))
	if err != nil {
		t.Fatal(err)
	}
	graph := &countingViTForwardGraphBackend{
		Backend: metal,
		graph:   metal.(vitForwardGraphCapability),
	}
	images := tensor.Randn(tensor.F32, 29, tensor.Shape{1, 3, 64, 64})
	ctx := backend.NewContext().WithBackend(graph)
	want, err := model.Forward(ctx.WithOpBackend(backend.OpMatMul, backend.Metal), images)
	if err != nil {
		t.Fatal(err)
	}
	got, err := model.Forward(ctx, images)
	if err != nil {
		t.Fatal(err)
	}
	closeViTLossGradF32(t, "twelve-block forward logits", got, want)
	if graph.runs != 1 {
		t.Fatalf("got %d graph calls, want 1", graph.runs)
	}
	objective := &countingViTLossGradBackend{Backend: metal, capability: metal.(vitLossGradCapability)}
	targets := tensor.New(tensor.F32, tensor.Shape{1})
	_, grads, err := model.LossAndGrad(backend.NewContext().WithBackend(objective), images, targets)
	if err != nil || len(grads) != len(model.Params()) || objective.calls != 0 {
		t.Fatalf("training fallback produced %d gradients, %d graph calls, error %v", len(grads), objective.calls, err)
	}
}
