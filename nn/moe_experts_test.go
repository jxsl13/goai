package nn_test

import (
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestMoEExpertBranches(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	const dim = 32
	for _, mode := range []string{"shared", "frozen", "gate-only", "up-only", "down-only", "hook", "anomaly", "aliased"} {
		t.Run(mode, func(t *testing.T) {
			m := nn.NewSparseMoE(tensor.F32, dim, 64, 16, 2, 123)
			x := tensor.New(tensor.F32, tensor.Shape{257, dim})
			for i := range x.Numel() {
				x.Storage().F32()[i] = float32(math.Sin(float64(i*71 + 31)))
			}
			if mode == "shared" {
				for _, e := range m.Experts {
					e.Wgate = m.Experts[0].Wgate
				}
			}
			if mode == "aliased" {
				for _, e := range m.Experts {
					e.Wgate = e.Wup
				}
			}
			inputs := append(m.Params(), x)
			if mode == "frozen" {
				inputs = []*tensor.Tensor{x, m.Router.W, m.Experts[0].Wgate}
			}
			if mode == "gate-only" || mode == "up-only" || mode == "down-only" {
				inputs = nil
				for _, e := range m.Experts {
					switch mode {
					case "gate-only":
						inputs = append(inputs, e.Wgate)
					case "up-only":
						inputs = append(inputs, e.Wup)
					case "down-only":
						inputs = append(inputs, e.Wdown)
					}
				}
			}
			run := func(control bool) []*tensor.Tensor {
				var opts []autograd.TapeOption
				if mode == "anomaly" {
					opts = append(opts, autograd.WithAnomalyDetection())
				}
				tape := autograd.NewTapeOn(cpu, opts...)
				ctx := tape.Context()
				if control {
					ctx = ctx.WithOpBackend(backend.OpMul, backend.CPU)
				}
				y, _, err := m.Forward(ctx, x)
				if err != nil {
					t.Fatal(err)
				}
				hooks := 0
				if mode == "hook" {
					tape.RegisterGradHook(x, func(g *tensor.Tensor) *tensor.Tensor { hooks++; return g })
				}
				if err = tape.BackwardOnce(y, inputs); err != nil {
					t.Fatal(err)
				}
				if mode == "hook" && hooks != 1 {
					t.Fatalf("hook fired %d times", hooks)
				}
				if mode == "frozen" && tape.Grad(m.Experts[0].Wup) != nil {
					t.Fatal("unrequested gradient retained")
				}
				results := []*tensor.Tensor{y}
				for _, p := range inputs {
					results = append(results, tape.Grad(p))
				}
				return results
			}
			want, got := run(true), run(false)
			for i, a := range want {
				b := got[i]
				if a == nil || b == nil {
					if a != b {
						t.Fatalf("gradient presence differs at %d", i)
					}
					continue
				}
				if !a.Shape().Equal(b.Shape()) {
					t.Fatalf("shape differs at %d", i)
				}
				for j, v := range a.Storage().F32() {
					if math.Float32bits(v) != math.Float32bits(b.Storage().F32()[j]) {
						t.Fatalf("tensor %d element %d differs", i, j)
					}
				}
			}
		})
	}
}
