package cpu_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestHalfCrossEntropyParity(t *testing.T) {
	cpu, ref := backend.NewContext().WithBackend(cpuBackend(t)), backend.NewContext().WithBackend(backend.Reference())
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		const rows, width = 17, 2051
		logits, err := tensor.Randn(dt, 13, tensor.Shape{rows, width + 2}).Slice(1, 1, width+1)
		if err != nil {
			t.Fatal(err)
		}
		targets := tensor.New(tensor.F64, tensor.Shape{rows})
		for i := range rows {
			targets.SetF64(float64(2049-i), i)
		}
		for _, red := range []backend.Reduction{backend.ReductionMean, backend.ReductionSum, backend.ReductionNone} {
			for _, mask := range []int{0, 1, rows} {
				a := backend.CrossEntropyAttrs{Reduction: red, HasIgnoreIndex: true, IgnoreIndex: -100}
				if mask != 0 {
					a.LabelSmoothing = 0.1
					a.ZLoss = 1e-4
				}
				for i := range rows {
					id := 2049 - i
					if i < mask {
						id = -100
					}
					targets.SetF64(float64(id), i)
				}
				up := tensor.Ones(dt, tensor.Shape{})
				if red == backend.ReductionNone {
					up = tensor.Randn(dt, 41, tensor.Shape{rows})
				}
				for _, op := range []backend.Op{backend.OpCrossEntropy, backend.OpCrossEntropyBackward} {
					args := []*tensor.Tensor{logits, targets}
					if op == backend.OpCrossEntropyBackward {
						args = append(args, up)
					}
					got, err := backend.Execute(cpu, op, args, a)
					if err != nil {
						t.Fatal(err)
					}
					want, err := backend.Execute(ref, op, args, a)
					if err != nil {
						t.Fatal(err)
					}
					if !got[0].Shape().Equal(want[0].Shape()) || !slices.Equal(got[0].Storage().U16()[:got[0].Numel()], want[0].Storage().U16()[:want[0].Numel()]) {
						t.Fatalf("%v %v reduction %v mask %d mismatch", dt, op, red, mask)
					}
				}
			}
		}
	}
}
