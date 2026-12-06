//go:build darwin && cgo

package metal_test

import (
	"runtime"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

type vitHostPlanner interface {
	ViTGraphHostBackend(backend.ViTLossAndGradAttrs, bool) backend.Backend
}

type countingViTHostBackend struct {
	backend.Backend
	host    vitHostPlanner
	forward vitForwardGraphCapability
	train   vitLossGradCapability
	routes  int
	graphs  int
}

func (b *countingViTHostBackend) ViTGraphHostBackend(a backend.ViTLossAndGradAttrs, train bool) backend.Backend {
	host := b.host.ViTGraphHostBackend(a, train)
	if host != nil {
		b.routes++
	}
	return host
}

func (b *countingViTHostBackend) ViTForwardF32(in []*tensor.Tensor, a backend.ViTLossAndGradAttrs) (*tensor.Tensor, bool, error) {
	b.graphs++
	return b.forward.ViTForwardF32(in, a)
}

func (b *countingViTHostBackend) ViTLossAndGradF32(in []*tensor.Tensor, a backend.ViTLossAndGradAttrs) (*tensor.Tensor, []*tensor.Tensor, bool, error) {
	b.graphs++
	return b.train.ViTLossAndGradF32(in, a)
}

func TestViTSmallHostRoute(t *testing.T) {
	if runtime.GOARCH != "arm64" {
		t.Skip("host crossover applies to Apple Silicon")
	}
	metal, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("CPU unavailable")
	}
	probe := &countingViTHostBackend{
		Backend: metal,
		host:    metal.(vitHostPlanner),
		forward: metal.(vitForwardGraphCapability),
		train:   metal.(vitLossGradCapability),
	}
	m, err := vision.NewViT(3, 16, 10, 7,
		vision.WithViTPatch(4), vision.WithViTDim(32), vision.WithViTDepth(2), vision.WithViTHeads(2))
	if err != nil {
		t.Fatal(err)
	}
	ctx := backend.NewContext().WithBackend(probe)
	reference := backend.NewContext().WithBackend(cpu)
	images := tensor.Randn(tensor.F32, 29, tensor.Shape{1, 3, 16, 16})
	targets := tensor.New(tensor.F32, tensor.Shape{1})
	want, err := m.Forward(reference, images)
	if err != nil {
		t.Fatal(err)
	}
	got, err := m.Forward(ctx, images)
	if err != nil {
		t.Fatal(err)
	}
	closeViTLossGradF32(t, "forward logits", got, want)

	wantLoss, wantGrads, err := m.LossAndGrad(reference, images, targets)
	if err != nil {
		t.Fatal(err)
	}
	gotLoss, gotGrads, err := m.LossAndGrad(ctx, images, targets)
	if err != nil {
		t.Fatal(err)
	}
	closeViTLossGradF32(t, "loss", gotLoss, wantLoss)
	for i, want := range wantGrads {
		closeViTLossGradF32(t, "parameter gradient", gotGrads[i], want)
	}
	if probe.routes != 2 || probe.graphs != 0 {
		t.Fatalf("got %d CPU routes and %d graph calls", probe.routes, probe.graphs)
	}

	routed := ctx.WithOpBackend(backend.OpMatMul, backend.Metal)
	if _, err := m.Forward(routed, images); err != nil {
		t.Fatal(err)
	}
	tape := autograd.NewTapeOn(metal)
	if _, err := m.Forward(ctx.WithRecorder(tape), images); err != nil {
		t.Fatal(err)
	}
	if probe.routes != 2 || probe.graphs != 0 || tape.Len() == 0 {
		t.Fatalf("explicit routing or recording changed automatic selection")
	}
}
