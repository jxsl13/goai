package cpu

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestGPTCrossEntropyGradIntoLogitsMatchesSeparateOps(t *testing.T) {
	ctx := backend.NewContext().WithBackend(std)
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		t.Run(dtype.String(), func(t *testing.T) {
			const batch, classes = 37, 513
			logits := tensor.New(dtype, tensor.Shape{batch, classes})
			targets := tensor.New(tensor.F64, tensor.Shape{batch})
			for i := range batch {
				targets.SetF64(float64((i*3+1)%classes), i)
				for j := range classes {
					logits.SetF64(math.Sin(float64(i*9+j)*0.3)*8, i, j)
				}
			}
			attrs := backend.CrossEntropyAttrs{Reduction: backend.ReductionMean}
			inputs := []*tensor.Tensor{logits, targets}
			wantLoss, err := backend.Execute(ctx, backend.OpCrossEntropy, inputs, attrs)
			if err != nil {
				t.Fatal(err)
			}
			cotangent := tensor.Full(dtype, tensor.Shape{}, 1)
			wantGrad, err := backend.Execute(ctx, backend.OpCrossEntropyBackward, append(inputs, cotangent), attrs)
			if err != nil {
				t.Fatal(err)
			}
			gotLoss := std.GPTCrossEntropyGradIntoLogits(ctx, logits, targets)
			if dtype == tensor.F32 && f32NativeKernels {
				if gotLoss != nil {
					t.Fatal("expected experimental float32 dispatch to stay on its existing path")
				}
				return
			}
			if gotLoss == nil || math.Float64bits(gotLoss.AtF64()) != math.Float64bits(wantLoss[0].AtF64()) {
				t.Fatalf("loss = %v, want %v", gotLoss, wantLoss[0])
			}
			for i := range batch {
				for j := range classes {
					want := wantGrad[0].AtF64(i, j)
					if got := logits.AtF64(i, j); math.Float64bits(got) != math.Float64bits(want) {
						t.Fatalf("gradient[%d,%d] = %x, want %x", i, j, got, want)
					}
				}
			}
			first := logits.AtF64(0, 0)
			targets.SetF64(classes, 0)
			if loss := std.GPTCrossEntropyGradIntoLogits(ctx, logits, targets); loss != nil || logits.AtF64(0, 0) != first {
				t.Fatal("invalid targets modified the logits")
			}
		})
	}
}
