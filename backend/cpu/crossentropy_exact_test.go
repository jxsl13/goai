package cpu

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/tensor"
)

func TestParallelCrossEntropyExactReductions(t *testing.T) {
	// With every third row ignored these retain 24 and 8 rows. Exercise
	// both batch factors and the vector maximum with a one-element tail.
	t.Run("24 retained", func(t *testing.T) { checkExactReductions(t, 37, 113) })
	t.Run("8 retained", func(t *testing.T) { checkExactReductions(t, 13, 257) })
}

func checkExactReductions(t *testing.T, rows, classes int) {
	ctx := backend.NewContext().WithBackend(std)
	ref := ctx.WithBackend(backend.Reference())
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		storage := tensor.New(dtype, tensor.Shape{classes, rows})
		for i := range classes {
			for j := range rows {
				storage.SetF64(float64((i*31+j*19)%117-58)/11, i, j)
			}
		}
		logits, err := storage.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, allIgnored := range []bool{false, true} {
			targets := tensor.New(tensor.F64, tensor.Shape{rows})
			for i := range rows {
				index := 3 * i % classes
				if allIgnored || i%3 == 0 {
					index = -100
				}
				targets.SetF64(float64(index), i)
			}
			for _, reduction := range []backend.Reduction{backend.ReductionMean, backend.ReductionSum, backend.ReductionNone} {
				name := fmt.Sprintf("%v/reduction%v/allIgnored%v", dtype, reduction, allIgnored)
				t.Run(name, func(t *testing.T) {
					attrs := backend.CrossEntropyAttrs{
						LabelSmoothing: 0.1, ZLoss: 0.003, Reduction: reduction,
						HasIgnoreIndex: true, IgnoreIndex: -100,
					}
					cotangent := tensor.Full(dtype, tensor.Shape{}, -0.75)
					if reduction == backend.ReductionNone {
						cotangent = tensor.New(dtype, tensor.Shape{rows})
						for i := range rows {
							cotangent.SetF64(float64(i-19)/8, i)
						}
					}
					for _, tc := range []struct {
						op     backend.Op
						inputs []*tensor.Tensor
						kernel func(*backend.Context, []*tensor.Tensor, backend.Attrs) ([]*tensor.Tensor, error)
					}{
						{backend.OpCrossEntropy, []*tensor.Tensor{logits, targets}, crossEntropyExactCPU},
						{backend.OpCrossEntropyBackward, []*tensor.Tensor{logits, targets, cotangent}, crossEntropyBackwardExactCPU},
					} {
						want, err := backend.Execute(ref, tc.op, tc.inputs, attrs)
						if err != nil {
							t.Fatal(err)
						}
						got, err := tc.kernel(ctx, tc.inputs, attrs)
						if err != nil {
							t.Fatal(err)
						}
						if !got[0].Shape().Equal(want[0].Shape()) {
							t.Fatalf("%v output shape = %v, want %v", tc.op, got[0].Shape(), want[0].Shape())
						}
						for i := range want[0].Numel() {
							index := tensor.Unravel(i, want[0].Shape())
							a, b := got[0].AtF64(index...), want[0].AtF64(index...)
							if math.Float64bits(a) != math.Float64bits(b) && !(math.IsNaN(a) && math.IsNaN(b)) {
								t.Fatalf("%v at %v = %g, want %g", tc.op, index, a, b)
							}
						}
					}
				})
			}
		}
	}
}

func TestParallelCrossEntropyReadsOffsetRows(t *testing.T) {
	const rows, classes = 47, 1024
	ctx := backend.NewContext().WithBackend(std)
	backing := tensor.New(tensor.F32, tensor.Shape{rows + 1, classes + 2})
	for i := range backing.Storage().F32() {
		backing.Storage().F32()[i] = float32((i*73)%77-38) / 5
	}
	logits, err := backing.Slice(0, 1, rows+1)
	if err != nil {
		t.Fatal(err)
	}
	logits, err = logits.Slice(1, 1, classes+1)
	if err != nil {
		t.Fatal(err)
	}
	storage, offset, stride := crossEntropyLogitsRows(logits)
	if storage != backing.Storage() || offset != classes+3 || stride != classes+2 {
		t.Fatal("padded row view was materialized or addressed incorrectly")
	}
	targets := tensor.Full(tensor.F32, tensor.Shape{rows}, classes-1)
	in := []*tensor.Tensor{logits, targets}
	got, err := crossEntropyExactCPU(ctx, in, nil)
	if err != nil {
		t.Fatal(err)
	}
	want, err := backend.Execute(ctx.WithBackend(backend.Reference()), backend.OpCrossEntropy, in, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got[0].AtF64() != want[0].AtF64() {
		t.Fatalf("loss = %g, want %g", got[0].AtF64(), want[0].AtF64())
	}
}
