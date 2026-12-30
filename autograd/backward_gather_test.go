package autograd_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func TestBackwardOnceGatherGroups(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	for _, tc := range []struct {
		name string
		ids  []float64
		cot  []float32
		want float32
	}{
		// Reverse order gives (2^25 - 2^25) + 1. Forward order loses the 1.
		{"reverse", []float64{0, 1, 0, 1, 0, 1}, []float32{1, 1, -1 << 25, 2, 1 << 25, 3}, 1},
		// The repeated index must be reduced locally before adding the other
		// lookup's gradient. Combining these scatters would lose the 1.
		{"duplicate", []float64{0, 0, 0, 1}, []float32{1 << 25, -1 << 25, 1, 2}, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			table := tensor.New(tensor.F32, tensor.Shape{2, 1})
			ids := tensor.FromFloat64(tensor.Shape{len(tc.ids)}, tc.ids)
			tape := autograd.NewTapeOn(cpu)
			ctx := tape.Context()
			var chunks []*tensor.Tensor
			for i := 0; i < len(tc.ids); i += 2 {
				part, err := ids.Slice(0, i, i+2)
				if err != nil {
					t.Fatal(err)
				}
				chunks = append(chunks, mustExec(t, ctx, backend.OpEmbed, table, part))
			}
			out := mustExec(t, ctx, backend.OpConcat, chunks...)
			cot := tensor.FromFloat32(out.Shape(), tc.cot)
			if err := tape.BackwardOnceGrad(out, cot, []*tensor.Tensor{table, chunks[0]}); err != nil {
				t.Fatal(err)
			}
			if got := tape.Grad(table).AtF64(0, 0); got != float64(tc.want) {
				t.Fatalf("sum got %g want %g", got, tc.want)
			}
			if got := tape.Grad(chunks[0]); got == nil || math.Float32bits(got.Storage().F32()[0]) != math.Float32bits(tc.cot[0]) {
				t.Fatal("missing or changed retained intermediate")
			}
			if tape.Grad(chunks[1]) != nil || tape.Len() != 0 {
				t.Fatal("consumed tape retained an unrequested intermediate")
			}
		})
	}
}
