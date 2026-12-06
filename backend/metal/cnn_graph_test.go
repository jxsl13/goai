//go:build darwin && cgo

package metal_test

import (
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

type cnnGraphCapability interface {
	CNNGraphF32([]*tensor.Tensor) ([]*tensor.Tensor, bool, error)
}

type countingCNNGraphBackend struct {
	backend.Backend
	capability cnnGraphCapability
	runs       int
}

func (b *countingCNNGraphBackend) CNNGraphF32(in []*tensor.Tensor) ([]*tensor.Tensor, bool, error) {
	out, supported, err := b.capability.CNNGraphF32(in)
	if supported {
		b.runs++
	}
	return out, supported, err
}

func TestCNNGraphMetalParity(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	capability := be.(cnnGraphCapability)
	for _, name := range []string{"random", "pooling ties", "zeros"} {
		t.Run(name, func(t *testing.T) {
			m, err := vision.NewCNN(3, 10, 11)
			if err != nil {
				t.Fatal(err)
			}
			x := tensor.New(tensor.F32, tensor.Shape{2, 3, 16, 16})
			targets := tensor.New(tensor.F32, tensor.Shape{2})
			copy(targets.Storage().F32(), []float32{2, 7})
			random := rand.New(rand.NewPCG(123, 456))
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = random.Float32()
			}
			if name == "pooling ties" {
				for _, conv := range m.Convs {
					w := conv.W.Storage().F32()
					clear(w)
					shape := conv.W.Shape()
					for channel := range shape[0] {
						w[(channel*shape[1]+channel%shape[1])*9+4] = 1
						conv.B.Storage().F32()[channel] = 0.1
					}
				}
				for i, value := range x.Storage().F32() {
					if (i/16+i%16)%2 == 0 {
						x.Storage().F32()[i] = 0.5
					} else {
						x.Storage().F32()[i] = value * 0.45
					}
				}
			}

			if name == "zeros" {
				clear(x.Storage().F32())
			}

			tape := autograd.NewTapeOn(be)
			wantLogits, err := m.Forward(tape.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			wantLoss, err := nn.CrossEntropy(tape.Context(), wantLogits, targets)
			if err != nil {
				t.Fatal(err)
			}
			if err := tape.Backward(wantLoss); err != nil {
				t.Fatal(err)
			}

			observed := &countingCNNGraphBackend{Backend: be, capability: capability}
			ctx := backend.NewContext().WithBackend(observed)
			gotLogits, err := m.Forward(ctx, x)
			if err != nil {
				t.Fatal(err)
			}
			closeViTLossGradF32(t, "logits", gotLogits, wantLogits)
			gotLoss, grads, err := m.LossAndGrad(ctx, x, targets)
			if err != nil {
				t.Fatal(err)
			}
			closeViTLossGradF32(t, "loss", gotLoss, wantLoss)
			for i, param := range m.Params() {
				closeViTLossGradF32(t, "parameter gradient", grads[i], tape.Grad(param))
			}
			if observed.runs != 2 {
				t.Fatalf("Metal graph ran %d times, want one inference and one training call", observed.runs)
			}

			routed := ctx.WithOpBackend(backend.OpConv2D, backend.Metal)
			if _, _, err := m.LossAndGrad(routed, x, targets); err != nil {
				t.Fatal(err)
			}
			if _, err := m.Forward(ctx.WithRecorder(tape), x); err != nil {
				t.Fatal(err)
			}
			if observed.runs != 2 {
				t.Fatalf("routed and recorded calls must use eager execution, graph ran %d times", observed.runs)
			}

			targets.Storage().F32()[0] = 10
			inputs := append([]*tensor.Tensor{x, targets}, m.Params()...)
			if _, supported, err := capability.CNNGraphF32(inputs); supported || err != nil {
				t.Fatalf("graph accepted an out-of-range label, supported=%v, err=%v", supported, err)
			}
		})
	}
}

func TestCNNGraphReusesAndReplacesPlans(t *testing.T) {
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	model, err := vision.NewCNN(3, 5, 11)
	if err != nil {
		t.Fatal(err)
	}
	observed := &countingCNNGraphBackend{Backend: be, capability: be.(cnnGraphCapability)}
	ctx := backend.NewContext().WithBackend(observed)
	inferenceControl := ctx.WithRecorder(autograd.NewTapeOn(be))
	trainingControl := ctx.WithOpBackend(backend.OpConv2D, backend.Metal)
	batches := []int{1, 2, 1, 3, 4, 5, 1, 4}
	for _, batch := range batches {
		images := tensor.Randn(tensor.F32, uint64(batch), tensor.Shape{batch, 3, 8, 8})
		targets := tensor.New(tensor.F32, tensor.Shape{batch})
		want, err := model.Forward(inferenceControl, images)
		if err != nil {
			t.Fatal(err)
		}
		got, err := model.Forward(ctx, images)
		if err != nil {
			t.Fatal(err)
		}
		closeViTLossGradF32(t, "logits", got, want)

		wantLoss, wantGrads, err := model.LossAndGrad(trainingControl, images, targets)
		if err != nil {
			t.Fatal(err)
		}
		gotLoss, gotGrads, err := model.LossAndGrad(ctx, images, targets)
		if err != nil {
			t.Fatal(err)
		}
		closeViTLossGradF32(t, "loss", gotLoss, wantLoss)
		for i := range wantGrads {
			closeViTLossGradF32(t, "parameter gradient", gotGrads[i], wantGrads[i])
		}
	}
	if observed.runs != 2*len(batches) {
		t.Fatalf("Metal graph ran %d times, want %d", observed.runs, 2*len(batches))
	}

}

func TestCNNGraphHostCrossover(t *testing.T) {
	if runtime.GOARCH != "arm64" {
		t.Skip("host crossover applies to Apple Silicon")
	}
	be, ok := backend.Get(backend.Metal)
	if !ok {
		t.Skip("Metal unavailable")
	}
	planner := be.(interface {
		CNNGraphHostBackend([]*tensor.Tensor) backend.Backend
	})
	model, err := vision.NewCNN(3, 10, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		batch, side int
		train, host bool
	}{
		{1, 16, false, true},
		{1, 16, true, true},
		{2, 32, false, true},
		{2, 32, true, false},
		{8, 32, false, false},
		{8, 32, true, false},
	} {
		images := tensor.Randn(tensor.F32, 7, tensor.Shape{tc.batch, 3, tc.side, tc.side})
		var targets *tensor.Tensor
		if tc.train {
			targets = tensor.New(tensor.F32, tensor.Shape{tc.batch})
		}
		in := append([]*tensor.Tensor{images, targets}, model.Params()...)
		host := planner.CNNGraphHostBackend(in)
		if (host != nil) != tc.host || host != nil && host.Name() != backend.CPU {
			t.Fatalf("batch=%d side=%d train=%v: backend %v, want host=%v", tc.batch, tc.side, tc.train, host, tc.host)
		}
	}
}
