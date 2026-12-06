//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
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
