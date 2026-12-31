package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type sequenceStep func(*backend.Context, *tensor.Tensor, *tensor.Tensor, *tensor.Tensor, []int) (*tensor.Tensor, *tensor.Tensor, error)

func BenchmarkGSPOTraining(b *testing.B) {
	benchGSPO(b, func(ctx *backend.Context, x, old, adv *tensor.Tensor, lengths []int) (*tensor.Tensor, *tensor.Tensor, error) {
		tape := autograd.NewTapeOn(ctx.Backend)
		y, err := nn.GSPOLoss(tape.Context(), x, old, adv, lengths)
		if err != nil {
			return nil, nil, err
		}
		if err = tape.BackwardOnce(y, []*tensor.Tensor{x}); err != nil {
			return nil, nil, err
		}
		return y, tape.Grad(x), nil
	})
}

func benchGSPO(b *testing.B, step sequenceStep) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, size := range [][2]int{{8, 128}, {64, 512}, {256, 512}, {8, 32768}, {2048, 64}} {
		groups, width := size[0], size[1]
		for _, ragged := range []bool{false, true} {
			lengths := make([]int, groups)
			for i := range lengths {
				lengths[i] = width
				if ragged {
					lengths[i] += (i%8*2 - 7) * (width / 10)
				}
			}
			for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
				b.Run(fmt.Sprintf("%dx%d-%t-%s", groups, width, ragged, dt), func(b *testing.B) {
					vector := func(n, period, shift int) *tensor.Tensor {
						x := tensor.New(dt, tensor.Shape{n})
						for i := range n {
							x.SetF64(float64(i*71%period+shift)/256, i)
						}
						return x
					}
					n := groups * width
					x, old, adv := vector(n, 251, -512), vector(n, 227, -500), vector(groups, 197, -98)
					b.ReportAllocs()
					for b.Loop() {
						loss, grad, err := step(ctx, x, old, adv, lengths)
						if err != nil || loss == nil || grad == nil {
							b.Fatalf("GSPO: %v", err)
						}
					}
				})
			}
		}
	}
}
