package vision_test

import (
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

type cnnCPUParameterGradients interface {
	Conv2DParameterGradients(*backend.Context, []*tensor.Tensor, backend.Attrs) ([]*tensor.Tensor, error)
}

type countingCNNCPUBackend struct {
	backend.Backend
	gradient cnnCPUParameterGradients
	input    *tensor.Tensor
	calls    int
}

func (b *countingCNNCPUBackend) Conv2DParameterGradients(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	b.calls++
	b.input = in[0]
	return b.gradient.Conv2DParameterGradients(ctx, in, attrs)
}

func TestCNNLossAndGradOmitsOnlyImageGradient(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	capability := cpu.(cnnCPUParameterGradients)

	for _, test := range []struct {
		name      string
		shape     tensor.Shape
		channels  []int
		wantCalls int
	}{
		{name: "two stages", shape: tensor.Shape{8, 3, 16, 16}, channels: []int{8, 16}, wantCalls: 1},
		{name: "image also used as weights", shape: tensor.Shape{2, 1, 2, 2}, channels: []int{2}},
	} {
		t.Run(test.name, func(t *testing.T) {
			model, err := vision.NewCNN(test.shape[1], 3, 5, vision.WithChannels(test.channels...))
			if err != nil {
				t.Fatal(err)
			}
			images := tensor.Randn(tensor.F32, 29, test.shape)
			if test.wantCalls == 0 {
				first := model.Convs[0]
				first.W, first.Stride, first.Pad = images, 2, 1
			}
			targets := tensor.New(tensor.F32, tensor.Shape{test.shape[0]})
			targets.SetF64(1, 1)
			tape := autograd.NewTapeOn(cpu)
			logits, err := model.Forward(tape.Context(), images)
			if err != nil {
				t.Fatal(err)
			}
			wantLoss, err := nn.CrossEntropy(tape.Context(), logits, targets)
			if err != nil {
				t.Fatal(err)
			}
			if err := tape.Backward(wantLoss); err != nil {
				t.Fatal(err)
			}

			observed := &countingCNNCPUBackend{Backend: cpu, gradient: capability}
			ctx := backend.NewContext().WithBackend(observed)
			gotLoss, grads, err := model.LossAndGrad(ctx, images, targets)
			if err != nil {
				t.Fatal(err)
			}
			if observed.calls != test.wantCalls || observed.calls > 0 && observed.input != images {
				t.Fatalf("parameter-only convolution ran %d times, expected %d for the image input", observed.calls, test.wantCalls)
			}
			if gotLoss.AtF64() != wantLoss.AtF64() {
				t.Fatalf("loss %v, want %v", gotLoss.AtF64(), wantLoss.AtF64())
			}
			for i, parameter := range model.Params() {
				want, got := tape.Grad(parameter), grads[i]
				for j := range want.Numel() {
					idx := tensor.Unravel(j, want.Shape())
					if got.AtF64(idx...) != want.AtF64(idx...) {
						t.Fatalf("gradient %d at %v differs from the full tape", i, idx)
					}
				}
			}
		})
	}
}
