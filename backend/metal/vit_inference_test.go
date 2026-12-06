//go:build darwin && cgo

package metal_test

import (
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type vitInferenceCapability interface {
	NewViTInferenceSessionF32([]*tensor.Tensor, backend.ViTLossAndGradAttrs) (backend.ViTInferenceSession, bool, error)
}

type countingViTInferenceBackend struct {
	backend.Backend
	resident vitInferenceCapability
	runs     int
}

func (b *countingViTInferenceBackend) NewViTInferenceSessionF32(in []*tensor.Tensor, a backend.ViTLossAndGradAttrs) (backend.ViTInferenceSession, bool, error) {
	out, supported, err := b.resident.NewViTInferenceSessionF32(in, a)
	if supported {
		b.runs++
	}
	return out, supported, err
}

func TestViTInferenceSessionMetalSnapshot(t *testing.T) {
	metal, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	capability := &countingViTInferenceBackend{Backend: metal, resident: metal.(vitInferenceCapability)}
	ctx := backend.NewContext().WithBackend(capability)
	model := newPreNormFFNViT(t)
	images, _ := preNormFFNViTInputs()
	images, err := images.Slice(0, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	other := tensor.Randn(tensor.F32, 73, images.Shape())
	full := backend.NewContext().WithBackend(metal)
	want, err := model.Forward(full, images)
	if err != nil {
		t.Fatal(err)
	}
	wantOther, err := model.Forward(full, other)
	if err != nil {
		t.Fatal(err)
	}
	first, err := model.NewInferenceSession(ctx, images.Shape()[0])
	if err != nil {
		t.Fatal(err)
	}
	defer first.Close()

	model.Head.B.SetF64(model.Head.B.AtF64(0)+1, 0)
	changed, err := model.Forward(full, images)
	if err != nil {
		t.Fatal(err)
	}
	second, err := model.NewInferenceSession(ctx, images.Shape()[0])
	if err != nil {
		t.Fatal(err)
	}
	defer second.Close()

	got, err := first.Forward(images)
	if err != nil {
		t.Fatal(err)
	}
	closeViTLossGradF32(t, "original weights", got, want)
	got, err = first.Forward(other)
	if err != nil {
		t.Fatal(err)
	}
	closeViTLossGradF32(t, "second input", got, wantOther)
	got, err = second.Forward(images)
	if err != nil {
		t.Fatal(err)
	}
	closeViTLossGradF32(t, "changed weights", got, changed)
	if capability.runs != 2 {
		t.Fatalf("got %d resident sessions, want 2", capability.runs)
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := first.Forward(images); err == nil {
		t.Fatal("closed inference session accepted an input")
	}
}
