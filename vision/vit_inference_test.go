package vision_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func TestViTInferenceSessionPortableSnapshot(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	model, err := vision.NewViT(1, 8, 2, 1,
		vision.WithViTPatch(2), vision.WithViTDim(8),
		vision.WithViTDepth(2), vision.WithViTHeads(2), vision.WithViTMLP(16))
	if err != nil {
		t.Fatal(err)
	}
	images := tensor.Randn(tensor.F32, 29, tensor.Shape{2, 1, 8, 8})
	want, err := model.Forward(ctx, images)
	if err != nil {
		t.Fatal(err)
	}
	session, err := model.NewInferenceSession(ctx, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	model.Head.B.SetF64(model.Head.B.AtF64(0)+1, 0)
	got, err := session.Forward(images)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got.Storage().F32(), want.Storage().F32()) {
		t.Fatal("portable session did not keep its original weights")
	}
	if _, err := session.Forward(tensor.New(tensor.F32, tensor.Shape{1, 1, 8, 8})); err == nil {
		t.Fatal("inference session accepted the wrong batch size")
	}
	if err := session.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := session.Forward(images); err == nil {
		t.Fatal("closed inference session accepted an input")
	}
}
