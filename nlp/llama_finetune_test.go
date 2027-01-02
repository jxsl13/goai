package nlp_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleLlama_PrepareFineTune() {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 512, Ctx: 8, Dim: 16, Heads: 2, KVHeads: 1, Layers: 2, Hidden: 32}, 31, tensor.BF16)
	if err != nil {
		panic(err)
	}
	batch, err := m.PrepareFineTune(nil, []int{1, 2, 7, 259}, 1)
	if err != nil {
		panic(err)
	}
	params := batch.Params()
	opt := nn.NewAdamW(params, 0.001, 0.01)
	targets := tensor.FromFloat64(tensor.Shape{4}, []float64{-100, -100, 259, 9})
	for range 2 {
		_, grads, err := batch.LossAndGrad(targets, nn.WithIgnoreIndex(-100))
		if err != nil {
			panic(err)
		}
		byParam := make(map[*tensor.Tensor]*tensor.Tensor)
		for i, p := range params {
			byParam[p] = grads[i]
		}
		if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor { return byParam[p] }); err != nil {
			panic(err)
		}
	}
	fmt.Println(len(params), len(m.Params()))
	// Output: 11 21
}

func TestLlamaFineTuneBatch(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	cfg := nlp.LlamaConfig{Vocab: 263, Ctx: 8, Dim: 16, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 32, Eps: 1e-5}
	tokens := []int{1, 257, 4, 257, 7, 3, 7}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for frozen := range 3 {
			t.Run(fmt.Sprintf("%v-%d", dt, frozen), func(t *testing.T) {
				m, err := nlp.NewLlamaWithDtype(cfg, 5, dt)
				if err != nil {
					t.Fatal(err)
				}
				if frozen == 0 {
					m.Config.EmbeddingMult = 1.5
					m.Config.ResidualMult = 0.75
					m.Config.LogitsScale = 2
				}
				input := slices.Clone(tokens)
				batch, err := m.PrepareFineTune(ctx, input, frozen)
				if err != nil {
					t.Fatal(err)
				}
				clear(input)
				params := batch.Params()
				start := 1 + 9*frozen
				if !slices.Equal(params, m.Params()[start:]) {
					t.Fatal("parameter order")
				}
				opt := nn.NewAdamW(params, 0.001, 0.01)
				for step := range 5 {
					labels := tensor.FromFloat64(tensor.Shape{7}, []float64{257, 4, 257, 7, 3, 7, 9})
					var opts []nn.CEOption
					if step != 0 {
						for j := range min(step*2, len(tokens)) {
							labels.SetF64(-100, j)
						}
						opts = []nn.CEOption{nn.WithIgnoreIndex(-100)}
						if step == 2 {
							labels.SetF64(-100, 5)
							opts = append(opts, nn.WithLabelSmoothing(0.1))
						}
						if step == 4 {
							opts = append(opts, nn.WithReduction(backend.ReductionSum))
						}
					}
					want, all, err := m.LossAndGrad(ctx, tokens, labels, opts...)
					if err != nil {
						t.Fatal(err)
					}
					got, grads, err := batch.LossAndGrad(labels, opts...)
					if err != nil {
						t.Fatal(err)
					}
					if want.AtF64() != got.AtF64() || len(grads) != len(params) {
						t.Fatalf("step %d loss or count", step)
					}
					byParam := make(map[*tensor.Tensor]*tensor.Tensor)
					for i, p := range params {
						g, w := grads[i], all[start+i]
						if g.Dtype() != dt || !g.Shape().Equal(p.Shape()) {
							t.Fatal("gradient layout")
						}
						for j := range g.Numel() {
							idx := tensor.Unravel(j, g.Shape())
							if math.Float64bits(g.AtF64(idx...)) != math.Float64bits(w.AtF64(idx...)) {
								t.Fatalf("step %d gradient %d[%d]", step, i, j)
							}
						}
						byParam[p] = g
					}
					if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor { return byParam[p] }); err != nil {
						t.Fatal(err)
					}
				}
			})
		}
	}
}

func TestLlamaFineTuneGuards(t *testing.T) {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 2, Layers: 1, Hidden: 32}, 31, tensor.F32)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{-1, 2} {
		if _, err = m.PrepareFineTune(nil, []int{1, 2}, n); err == nil {
			t.Fatal("invalid depth")
		}
	}
	batch, err := m.PrepareFineTune(nil, []int{1, 2}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err = batch.LossAndGrad(nil); err == nil {
		t.Fatal("nil targets")
	}
	block := m.Blocks[0]
	m.Blocks[0] = nil
	if _, _, err = batch.LossAndGrad(tensor.Ones(tensor.F64, tensor.Shape{2})); err == nil {
		t.Fatal("missing block")
	}
	m.Blocks[0] = block
	m.Config.EmbeddingMult = 2
	if _, _, err = batch.LossAndGrad(tensor.Ones(tensor.F64, tensor.Shape{2})); err == nil {
		t.Fatal("changed config")
	}
	m.Config.EmbeddingMult = 0
	m.Out, _ = m.TokEmb.Transpose(0, 1)
	if _, _, err = batch.LossAndGrad(tensor.Ones(tensor.F64, tensor.Shape{2})); err == nil {
		t.Fatal("changed output")
	}
	if _, err = m.PrepareFineTune(nil, []int{1, 2}, 1); err == nil {
		t.Fatal("tied output")
	}
	data := make([]float32, 513)
	m.TokEmb = tensor.WrapFloat32(tensor.Shape{32, 16}, data[:512])
	m.Out = tensor.WrapFloat32(tensor.Shape{16, 32}, data[1:])
	if _, err = m.PrepareFineTune(nil, []int{1, 2}, 1); err == nil {
		t.Fatal("overlapping wrapped output")
	}
}

// The baseline already prunes gradients for every frozen parameter.
func BenchmarkLlamaFineTune(b *testing.B) {
	benchmarkFineTune(b, []string{"Recompute", "Prepare", "Reuse"})
}

func BenchmarkLlamaFineTuneSession(b *testing.B) {
	benchmarkFineTune(b, []string{"Separate", "Session"})
}

func benchmarkFineTune(b *testing.B, modes []string) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	const rows, dim, vocab, layers = 128, 128, 4096, 6
	for _, dt := range []tensor.Dtype{tensor.BF16, tensor.F32} {
		for _, frozen := range []int{3, 5, 6} {
			for _, mode := range modes {
				b.Run(fmt.Sprintf("%s-%s-%d", mode, dt, frozen), func(b *testing.B) {
					m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: vocab, Ctx: rows, Dim: dim, Heads: 4, KVHeads: 2, Layers: layers, Hidden: 384, Eps: 1e-5}, 37, dt)
					if err != nil {
						b.Fatal(err)
					}
					for i, p := range m.Params() {
						if p.Ndim() == 1 {
							continue
						}
						for j := range p.Numel() {
							p.SetF64(float64((73*j+11*i)%251-125)/2048, j/p.Shape()[1], j%p.Shape()[1])
						}
					}
					tokens := make([]int, rows)
					targets := tensor.New(tensor.F64, tensor.Shape{rows})
					for i := range rows {
						tokens[i] = (i*73 + 11) % vocab
						id := ((i+1)*73 + 11) % vocab
						if i < rows-16 {
							id = -100
						}
						targets.SetF64(float64(id), i)
					}
					batch, err := m.PrepareFineTune(ctx, tokens, frozen)
					if err != nil {
						b.Fatal(err)
					}
					ps := batch.Params()
					indices := make(map[*tensor.Tensor]int, len(ps))
					for i, p := range ps {
						indices[p] = i
					}
					cfg := nlp.DefaultGPTAdamWConfig(0.001, 0.01)
					cfg.Eps = 1e-4
					var session *nlp.LlamaFineTuneSession
					var opt interface{ Step(nn.GradFn) error }
					if mode == "Session" {
						session, err = batch.NewAdamWSession(cfg)
						if err != nil {
							b.Fatal(err)
						}
					} else if mode == "Separate" && dt == tensor.F32 {
						adam := nn.NewAdamWF32(ps, cfg.LR, cfg.WeightDecay)
						adam.Eps = cfg.Eps
						opt = adam
					} else {
						adam := nn.NewAdamW(ps, cfg.LR, cfg.WeightDecay)
						adam.Eps = cfg.Eps
						opt = adam
					}
					step := func() {
						var grads []*tensor.Tensor
						switch mode {
						case "Session":
							if _, err := session.Step(batch, targets, nn.WithIgnoreIndex(-100)); err != nil {
								b.Fatal(err)
							}
							return
						case "Prepare":
							if _, err := m.PrepareFineTune(ctx, tokens, frozen); err != nil {
								b.Fatal(err)
							}
							return
						case "Recompute":
							tape := autograd.NewTapeOn(cpu)
							rec := tape.Context()
							h, err := m.ForwardHidden(rec, tokens)
							if err != nil {
								b.Fatal(err)
							}
							loss, err := nn.LinearCrossEntropy(rec, h, m.Out, targets, nn.WithIgnoreIndex(-100))
							if err != nil {
								b.Fatal(err)
							}
							if err = tape.BackwardOnce(loss, ps); err != nil {
								b.Fatal(err)
							}
							grads = make([]*tensor.Tensor, len(ps))
							for i, p := range ps {
								grads[i] = tape.Grad(p)
							}
						default:
							_, grads, err = batch.LossAndGrad(targets, nn.WithIgnoreIndex(-100))
							if err != nil {
								b.Fatal(err)
							}
						}
						if err = opt.Step(func(p *tensor.Tensor) *tensor.Tensor { return grads[indices[p]] }); err != nil {
							b.Fatal(err)
						}
					}
					step()
					b.ReportAllocs()
					for b.Loop() {
						step()
					}
				})
			}
		}
	}
}

func ExampleLlamaFineTuneBatch() {
	m, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 2, Layers: 2, Hidden: 32}, 11)
	if err != nil {
		panic(err)
	}
	batch, err := m.PrepareFineTune(nil, []int{1, 2, 7}, len(m.Blocks))
	if err != nil {
		panic(err)
	}
	params := batch.Params()
	fmt.Println(len(params), params[0] == m.Norm.Gamma, params[1] == m.Out)
	for _, ids := range [][]float64{{-100, -100, 9}, {-100, 7, 9}} {
		labels := tensor.FromFloat64(tensor.Shape{3}, ids)
		_, grads, err := batch.LossAndGrad(labels, nn.WithIgnoreIndex(-100))
		if err != nil {
			panic(err)
		}
		fmt.Println(grads[0].Numel(), grads[1].Numel())
	}
	// Output:
	// 2 true true
	// 16 512
	// 16 512
}
