package nlp_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	cpukernels "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleLlama_LossAndGrad() {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 512, Ctx: 8, Dim: 16, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 32}, 31, tensor.BF16)
	if err != nil {
		panic(err)
	}
	targets := tensor.FromFloat64(tensor.Shape{4}, []float64{-100, -100, 259, 9})
	loss, grads, err := m.LossAndGrad(nil, []int{1, 2, 7, 259}, targets, nn.WithIgnoreIndex(-100))
	if err != nil {
		panic(err)
	}
	fmt.Println(loss.Numel(), len(grads) == len(m.Params()))
	// Output: 1 true
}

func llamaDenseGrad(t testing.TB, m *nlp.Llama, ctx *backend.Context, tokens []int, targets *tensor.Tensor, opts ...nn.CEOption) (*tensor.Tensor, []*tensor.Tensor) {
	tape := autograd.NewTapeOn(ctx.Backend)
	rec := ctx.WithRecorder(tape)
	z, err := m.Forward(rec, tokens)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := nn.CrossEntropy(rec, z, targets, opts...)
	if err != nil {
		t.Fatal(err)
	}
	ps := m.Params()
	if err = tape.BackwardOnce(loss, ps); err != nil {
		t.Fatal(err)
	}
	for i, p := range ps {
		ps[i] = tape.Grad(p)
	}
	return loss, ps
}

func TestLlamaLossAndGrad(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	cfg := nlp.LlamaConfig{Vocab: 263, Ctx: 8, Dim: 16, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 32, Eps: 1e-5}
	tokens := []int{1, 257, 4, 257, 7, 3, 7}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		for _, mode := range []string{"full", "response", "scattered", "ignored", "vector", "granite", "recorded"} {
			t.Run(dt.String()+"/"+mode, func(t *testing.T) {
				m, err := nlp.NewLlamaWithDtype(cfg, 5, dt)
				if err != nil {
					t.Fatal(err)
				}
				targets := tensor.FromFloat64(tensor.Shape{7}, []float64{257, 4, 257, 7, 3, 7, 9})
				var opts []nn.CEOption
				run := ctx
				if mode == "recorded" {
					run = autograd.NewTapeOn(cpu).Context()
				} else if mode != "full" {
					opts = []nn.CEOption{nn.WithIgnoreIndex(-100)}
					for i := range tokens {
						if mode == "ignored" || mode == "scattered" && i%2 == 0 || mode != "scattered" && i < 5 {
							targets.SetF64(-100, i)
						}
					}
					if mode == "scattered" {
						opts = append(opts, nn.WithReduction(backend.ReductionSum), nn.WithLabelSmoothing(0.1), nn.WithZLoss(0.001))
					}
					if mode == "vector" {
						opts = append(opts, nn.WithReduction(backend.ReductionNone))
					}
					if mode == "granite" {
						m.Config.LogitsScale = 2
					}
				}
				loss, grads, err := m.LossAndGrad(run, tokens, targets, opts...)
				if err != nil {
					t.Fatal(err)
				}
				want, ref := llamaDenseGrad(t, m, ctx, tokens, targets, opts...)
				if len(grads) != len(ref) {
					t.Fatal("gradient count")
				}
				// Compacting changes GEMM dimensions. Verify the exact
				// projected objective as well as dense parity under ADR-0021.
				var projected []*tensor.Tensor
				if dt == tensor.F32 && cpukernels.F32NativeKernelsEnabled() && (mode == "response" || mode == "scattered") {
					tape := autograd.NewTapeOn(cpu)
					rec := tape.Context()
					hidden, err := m.ForwardHidden(rec, tokens)
					if err != nil {
						t.Fatal(err)
					}
					l, err := nn.LinearCrossEntropy(rec, hidden, m.Out, targets, opts...)
					if err != nil {
						t.Fatal(err)
					}
					ps := m.Params()
					if err = tape.BackwardOnce(l, ps); err != nil {
						t.Fatal(err)
					}
					for _, p := range ps {
						projected = append(projected, tape.Grad(p))
					}
					projected = append(projected, l)
				}
				for i, x := range append(grads, loss) {
					y := want
					if i < len(ref) {
						y = ref[i]
					}
					if x == nil || y == nil || !x.Shape().Equal(y.Shape()) || x.Dtype() != y.Dtype() {
						t.Fatalf("output %d layout", i)
					}
					for j := range x.Numel() {
						idx := tensor.Unravel(j, x.Shape())
						a, b := x.AtF64(idx...), y.AtF64(idx...)
						if projected != nil {
							if math.Float64bits(a) != math.Float64bits(projected[i].AtF64(idx...)) {
								t.Fatalf("projected output %d[%d] differs", i, j)
							}
							// Match nn.TestProjectedLoss. Masked zeros stay exact.
							if b != 0 && math.Abs(a-b) <= 1e-6+1e-5*math.Abs(b) {
								continue
							}
						}
						if a != b && !(math.IsNaN(a) && math.IsNaN(b)) {
							t.Fatalf("output %d[%d] got %g want %g", i, j, a, b)
						}
					}
				}
			})
		}
	}
}

func BenchmarkLlamaAdamWStep(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32} {
		for _, kept := range []int{128, 16, 1} {
			for _, mode := range []string{"Dense", "Private"} {
				b.Run(fmt.Sprintf("%s-%s-%d", mode, dt, kept), func(b *testing.B) {
					const rows, vocab = 128, 8192
					m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: vocab, Ctx: rows, Dim: 128, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 384, Eps: 1e-5}, 37, dt)
					if err != nil {
						b.Fatal(err)
					}
					ps := m.Params()
					indices := make(map[*tensor.Tensor]int, len(ps))
					for i, p := range ps {
						indices[p] = i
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
						if i < rows-kept {
							id = -100
						}
						targets.SetF64(float64(id), i)
					}
					var opts []nn.CEOption
					if kept < rows {
						opts = []nn.CEOption{nn.WithIgnoreIndex(-100)}
					}
					opt := nn.NewAdamW(ps, 0.001, 0.01)
					opt.Eps = 1e-4
					step := func() {
						var grads []*tensor.Tensor
						if mode == "Dense" {
							_, grads = llamaDenseGrad(b, m, ctx, tokens, targets, opts...)
						} else {
							_, grads, err = m.LossAndGrad(ctx, tokens, targets, opts...)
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

func TestLlamaLossAndGradInvalidInputs(t *testing.T) {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 2, Layers: 1, Hidden: 32}, 31, tensor.F16)
	if err != nil {
		t.Fatal(err)
	}
	for _, targets := range []*tensor.Tensor{nil, tensor.Ones(tensor.F64, tensor.Shape{2}), tensor.Full(tensor.F64, tensor.Shape{3}, 32)} {
		if _, _, err = m.LossAndGrad(nil, []int{1, 2, 3}, targets); err == nil {
			t.Fatal("invalid targets accepted")
		}
	}
}

func TestLlamaResponseAdamW(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	cfg := nlp.LlamaConfig{Vocab: 513, Ctx: 32, Dim: 64, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 128, Eps: 1e-5}
	tokens := make([]int, cfg.Ctx)
	for i := range tokens {
		tokens[i] = (73*i + 11) % cfg.Vocab
	}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		build := func() *nlp.Llama {
			m, err := nlp.NewLlamaWithDtype(cfg, 5, dt)
			if err != nil {
				t.Fatal(err)
			}
			return m
		}
		m, ref := build(), build()
		ps, want := m.Params(), ref.Params()
		opt, baseline := nn.NewAdamW(ps, 0.001, 0.01), nn.NewAdamW(want, 0.001, 0.01)
		opt.Eps, baseline.Eps = 1e-4, 1e-4
		update := func(o *nn.Adam, params, grads []*tensor.Tensor) {
			lookup := make(map[*tensor.Tensor]*tensor.Tensor)
			for i, p := range params {
				lookup[p] = grads[i]
			}
			if err := o.Step(func(p *tensor.Tensor) *tensor.Tensor { return lookup[p] }); err != nil {
				t.Fatal(err)
			}
		}
		for _, kept := range []int{32, 1, 16} {
			labels := tensor.Full(tensor.F64, tensor.Shape{cfg.Ctx}, -100)
			for i := cfg.Ctx - kept; i < cfg.Ctx; i++ {
				labels.SetF64(float64(tokens[(i+1)%cfg.Ctx]), i)
			}
			var opts []nn.CEOption
			if kept < cfg.Ctx {
				opts = []nn.CEOption{nn.WithIgnoreIndex(-100)}
			}
			loss, grads, err := m.LossAndGrad(ctx, tokens, labels, opts...)
			if err != nil {
				t.Fatal(err)
			}
			expected, other := llamaDenseGrad(t, ref, ctx, tokens, labels, opts...)
			if loss.AtF64() != expected.AtF64() {
				t.Fatalf("%v kept %d loss mismatch", dt, kept)
			}
			update(opt, ps, grads)
			update(baseline, want, other)
			for i, p := range ps {
				if !slices.Equal(p.Storage().U16()[:p.Numel()], want[i].Storage().U16()[:p.Numel()]) {
					t.Fatalf("%v kept %d parameter %d mismatch", dt, kept, i)
				}
			}
		}
	}
}
