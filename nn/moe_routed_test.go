package nn_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestSparseMoEPackedTraining(t *testing.T) {
	for _, tokens := range []int{67, 129} {
		t.Run(fmt.Sprintf("tokens%d", tokens), func(t *testing.T) { checkSparseMoEPackedTraining(t, tokens) })
	}
}
func checkSparseMoEPackedTraining(t *testing.T, tokens int) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	const dim, experts = 32, 8
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, tc := range []struct {
			k        int
			balanced bool
		}{{1, false}, {2, false}, {3, true}, {4, true}, {7, false}, {8, true}, {8, false}} {
			t.Run(fmt.Sprintf("%v/k%d/balance%v", dt, tc.k, tc.balanced), func(t *testing.T) {
				var opts []nn.SparseMoEOption
				if tc.balanced {
					opts = append(opts, nn.WithLossFreeBalance(.01))
				}
				rng := rand.New(rand.NewPCG(20, 14))
				storage := tensor.New(dt, tensor.Shape{dim, tokens})
				cot := tensor.New(dt, tensor.Shape{tokens, dim})
				for i := range tokens {
					for j := range dim {
						storage.SetF64(rng.NormFloat64()*.1, j, i)
						cot.SetF64(rng.NormFloat64(), i, j)
					}
				}
				x, err := storage.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				run := func(control, once bool) ([]*tensor.Tensor, int, []int) {
					model := nn.NewSparseMoE(dt, dim, 64, experts, tc.k, 42, opts...)
					// Keep one expert idle to check that its gradients remain absent.
					model.Router.B.SetF64(-100, experts-1)
					tape := autograd.NewTapeOn(cpu)
					ctx := tape.Context()
					if control {
						// An explicit route selects the original per-expert graph on
						// the same CPU backend.
						ctx = ctx.WithOpBackend(backend.OpMul, backend.CPU)
					}
					y, logits, err := model.Forward(ctx, x)
					if err != nil {
						t.Fatal(err)
					}
					nodes := tape.Len()
					params := append(model.Params(), x)
					if once {
						err = tape.BackwardOnceGrad(y, cot, params)
					} else {
						err = tape.BackwardGrad(y, cot)
					}
					if err != nil {
						t.Fatal(err)
					}
					values := []*tensor.Tensor{y, logits}
					for _, p := range params {
						values = append(values, tape.Grad(p))
					}
					return values, nodes, model.UpdateLoadBias()
				}
				want, controlNodes, loads := run(true, false)
				for _, once := range []bool{false, true} {
					got, nodes, gotLoads := run(false, once)
					if !slices.Equal(loads, gotLoads) {
						t.Fatalf("loads %v want %v", gotLoads, loads)
					}
					if (tc.k <= 3 || tokens >= 128) && nodes >= controlNodes {
						t.Fatalf("packed path not taken: %d vs %d nodes", nodes, controlNodes)
					}
					if tc.k >= 4 && tokens < 128 && nodes != controlNodes {
						t.Fatal("short dense route should keep the original graph")
					}
					for i, v := range want {
						if v == nil || got[i] == nil {
							if v != got[i] {
								t.Fatalf("gradient presence differs at %d", i)
							}
							continue
						}
						if !v.Shape().Equal(got[i].Shape()) {
							t.Fatalf("shape differs at %d", i)
						}
						for j := range v.Numel() {
							idx := tensor.Unravel(j, v.Shape())
							a, b := got[i].AtF64(idx...), v.AtF64(idx...)
							if math.Float64bits(a) != math.Float64bits(b) {
								t.Fatalf("once=%t value %d at %v got %.17g want %.17g", once, i, idx, a, b)
							}
						}
					}
				}
			})
		}
	}
}
