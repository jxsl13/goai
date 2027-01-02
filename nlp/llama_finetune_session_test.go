package nlp_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleLlamaFineTuneSession() {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 2, Layers: 2, Hidden: 32}, 11, tensor.F32)
	if err != nil {
		panic(err)
	}
	first, err := m.PrepareFineTune(nil, []int{1, 2, 7}, 1)
	if err != nil {
		panic(err)
	}
	second, err := m.PrepareFineTune(nil, []int{2, 5, 8}, 1)
	if err != nil {
		panic(err)
	}
	session, err := first.NewAdamWSession(nlp.DefaultGPTAdamWConfig(0.001, 0.01))
	if err != nil {
		panic(err)
	}
	for i, b := range []*nlp.LlamaFineTuneBatch{first, second} {
		labels := tensor.FromFloat64(tensor.Shape{3}, []float64{-100, -100, float64(9 + i)})
		loss, err := session.Step(b, labels, nn.WithIgnoreIndex(-100))
		if err != nil {
			panic(err)
		}
		fmt.Println(loss.Numel())
	}
	// Output:
	// 1
	// 1
}

func TestLlamaFineTuneSession(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, frozen := range []int{1, 2} {
			t.Run(fmt.Sprintf("%v-%d", dt, frozen), func(t *testing.T) {
				build := func() (*nlp.Llama, []*nlp.LlamaFineTuneBatch) {
					m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 512, Ctx: 32, Dim: 64, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 128, Eps: 1e-5}, 17, dt)
					if err != nil {
						t.Fatal(err)
					}
					var batches []*nlp.LlamaFineTuneBatch
					for _, n := range []int{32, 7} {
						ids := make([]int, n)
						for j := range ids {
							ids[j] = (37*j + n) % 512
						}
						batch, err := m.PrepareFineTune(ctx, ids, frozen)
						if err != nil {
							t.Fatal(err)
						}
						batches = append(batches, batch)
					}
					return m, batches
				}
				m, batches := build()
				ref, controls := build()
				cfg := nlp.DefaultGPTAdamWConfig(0.001, 0.03)
				cfg.Eps, cfg.Beta1, cfg.Beta2 = 1e-4, 0.88, 0.99
				s, err := batches[0].NewAdamWSession(cfg)
				if err != nil {
					t.Fatal(err)
				}
				if _, err = batches[0].NewAdamWSession(nlp.GPTAdamWConfig{}); err == nil {
					t.Fatal("invalid configuration")
				}
				ps := controls[0].Params()
				var update func(nn.GradFn) error
				if dt == tensor.F32 {
					opt := nn.NewAdamWF32(ps, cfg.LR, cfg.WeightDecay)
					opt.Eps, opt.Beta1, opt.Beta2 = cfg.Eps, cfg.Beta1, cfg.Beta2
					update = opt.Step
				} else {
					opt := nn.NewAdamW(ps, cfg.LR, cfg.WeightDecay)
					opt.Eps, opt.Beta1, opt.Beta2 = cfg.Eps, cfg.Beta1, cfg.Beta2
					update = opt.Step
				}
				check := func(x, y *tensor.Tensor) {
					t.Helper()
					if !x.Shape().Equal(y.Shape()) || x.Dtype() != y.Dtype() {
						t.Fatal("layout")
					}
					for i := range x.Numel() {
						idx := tensor.Unravel(i, x.Shape())
						if math.Float64bits(x.AtF64(idx...)) != math.Float64bits(y.AtF64(idx...)) {
							t.Fatalf("%v got %g want %g", idx, x.AtF64(idx...), y.AtF64(idx...))
						}
					}
				}
				var losses, expected []*tensor.Tensor
				for step := range 5 {
					i := step % 2
					n := []int{32, 7}[i]
					targets := tensor.Full(tensor.F64, tensor.Shape{n}, float64(257+step))
					var opts []nn.CEOption
					if step == 1 || step == 2 {
						for j := range n / 2 {
							targets.SetF64(-100, j)
						}
						opts = []nn.CEOption{nn.WithIgnoreIndex(-100)}
					}
					if step == 3 {
						opts = []nn.CEOption{nn.WithReduction(backend.ReductionNone)}
					}
					if step == 2 {
						if _, err = s.Step(controls[i], targets); err == nil {
							t.Fatal("accepted other model")
						}
						if _, err = s.Step(batches[i], tensor.Full(tensor.F64, tensor.Shape{n}, 512)); err == nil {
							t.Fatal("accepted invalid labels")
						}
					}
					got, err := s.Step(batches[i], targets, opts...)
					if err != nil {
						t.Fatal(err)
					}
					want, grads, err := controls[i].LossAndGrad(targets, opts...)
					if err != nil {
						t.Fatal(err)
					}
					lookup := map[*tensor.Tensor]*tensor.Tensor{}
					for j, p := range ps {
						lookup[p] = grads[j]
					}
					if err = update(func(p *tensor.Tensor) *tensor.Tensor { return lookup[p] }); err != nil {
						t.Fatal(err)
					}
					losses = append(losses, got)
					expected = append(expected, want)
					for j, x := range losses {
						check(x, expected[j])
					}
					other := ref.Params()
					for j, x := range m.Params() {
						check(x, other[j])
					}
				}
			})
		}
	}
}

func TestLlamaFineTuneSessionGuards(t *testing.T) {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 2, Layers: 2, Hidden: 32}, 11, tensor.F32)
	if err != nil {
		t.Fatal(err)
	}
	b, err := m.PrepareFineTune(nil, []int{1, 2, 7}, 1)
	if err != nil {
		t.Fatal(err)
	}
	cfg := nlp.DefaultGPTAdamWConfig(1e-3, 0.01)
	s, err := b.NewAdamWSession(cfg)
	if err != nil {
		t.Fatal(err)
	}
	other, err := m.PrepareFineTune(nil, []int{1, 2, 7}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = s.Step(other, tensor.Ones(tensor.F64, tensor.Shape{3})); err == nil {
		t.Fatal("different freeze depth")
	}
	cfg.Beta2 = math.Nextafter(1, 0)
	if _, err = b.NewAdamWSession(cfg); err == nil {
		t.Fatal("beta rounds to one in FP32")
	}
}
