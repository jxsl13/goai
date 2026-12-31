package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkPolicyTraining(b *testing.B) {
	benchPolicyTraining(b, false)
}
func BenchmarkPolicyDirect(b *testing.B) { benchPolicyTraining(b, true) }
func benchPolicyTraining(b *testing.B, direct bool) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU unavailable")
	}
	for _, n := range []int{128, 4096, 65536, 262144} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, kind := range []string{"ppo", "grpo"} {
				b.Run(fmt.Sprintf("%s-%d-%s", kind, n, dt), func(b *testing.B) {
					vector := func(period, shift int) *tensor.Tensor {
						x := tensor.New(dt, tensor.Shape{n})
						for i := range n {
							x.SetF64(float64(i*71%period+shift)/256, i)
						}
						return x
					}
					x, old, ref, adv := vector(251, -512), vector(227, -506), vector(239, -509), vector(197, -98)
					ctx := backend.NewContext().WithBackend(cpu)
					b.ReportAllocs()
					for b.Loop() {
						if direct {
							var loss, g *tensor.Tensor
							var err error
							if kind == "ppo" {
								loss, g, err = nn.PPOClipLossAndGrad(ctx, x, old, adv, 0.2)
							} else {
								loss, g, err = nn.GRPOLossAndGrad(ctx, x, old, ref, adv)
							}
							if err != nil || loss == nil || g == nil {
								b.Fatalf("detached policy result: %v", err)
							}
							continue
						}
						tape := autograd.NewTapeOn(cpu)
						var loss *tensor.Tensor
						var err error
						if kind == "ppo" {
							loss, err = nn.PPOClipLoss(tape.Context(), x, old, adv, 0.2)
						} else {
							loss, err = nn.GRPOLoss(tape.Context(), x, old, ref, adv)
						}
						if err != nil {
							b.Fatal(err)
						}
						if err = tape.BackwardOnce(loss, []*tensor.Tensor{x}); err != nil {
							b.Fatal(err)
						}
						if tape.Grad(x) == nil {
							b.Fatal("missing policy gradient")
						}
					}
				})
			}
		}
	}
}
