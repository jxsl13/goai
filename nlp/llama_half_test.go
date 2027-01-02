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

func ExampleNewLlamaWithDtype() {
	cfg := nlp.LlamaConfig{Vocab: 512, Ctx: 8, Dim: 16, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 32}
	model, err := nlp.NewLlamaWithDtype(cfg, 42, tensor.BF16)
	if err != nil {
		panic(err)
	}
	tape := autograd.NewTape()
	logits, err := model.Forward(tape.Context(), []int{257, 3, 7})
	if err != nil {
		panic(err)
	}
	targets := tensor.FromFloat64(tensor.Shape{3}, []float64{3, 7, 259})
	loss, err := nn.CrossEntropy(tape.Context(), logits, targets)
	if err != nil {
		panic(err)
	}
	if err = tape.BackwardOnce(loss, model.Params()); err != nil {
		panic(err)
	}
	fmt.Println(logits.Numel(), tape.Grad(model.TokEmb).Numel())
	// Output: 1536 8192
}

func llamaTrainingPass(t testing.TB, be backend.Backend, m *nlp.Llama, tokens []int, targets *tensor.Tensor) (*autograd.Tape, *tensor.Tensor) {
	tape := autograd.NewTapeOn(be)
	z, err := m.Forward(tape.Context(), tokens)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := nn.CrossEntropy(tape.Context(), z, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.BackwardOnce(loss, m.Params()); err != nil {
		t.Fatal(err)
	}
	return tape, loss
}

func TestLlamaTrainingDtypes(t *testing.T) {
	cfg := nlp.LlamaConfig{Vocab: 263, Ctx: 8, Dim: 12, Heads: 3, KVHeads: 1, Layers: 1, Hidden: 29}
	if _, err := nlp.NewLlamaWithDtype(cfg, 5, tensor.Invalid); err == nil {
		t.Fatal("accepted invalid dtype")
	}
	base, err := nlp.NewLlama(cfg, 5)
	if err != nil {
		t.Fatal(err)
	}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		m, err := nlp.NewLlamaWithDtype(cfg, 5, dt)
		if err != nil {
			t.Fatal(err)
		}
		for i, p := range m.Params() {
			want := base.Params()[i].Cast(dt)
			if p.Dtype() != dt || !p.Shape().Equal(want.Shape()) {
				t.Fatalf("parameter %d layout", i)
			}
			for j := range p.Numel() {
				idx := tensor.Unravel(j, p.Shape())
				if p.AtF64(idx...) != want.AtF64(idx...) {
					t.Fatalf("%v seeded parameter %d[%d]", dt, i, j)
				}
			}
		}
	}
}

func TestLlamaHalfTraining(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	cfg := nlp.LlamaConfig{Vocab: 2051, Ctx: 8, Dim: 16, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 32, Eps: 1e-5}
	tokens := []int{257, 2049, 13, 257, 3}
	targets := tensor.FromFloat64(tensor.Shape{5}, []float64{2049, 13, 257, 3, 7})
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		t.Run(dt.String(), func(t *testing.T) {
			m, err := nlp.NewLlamaWithDtype(cfg, 19, dt)
			if err != nil {
				t.Fatal(err)
			}
			x, err := m.Embed(backend.NewContext().WithBackend(cpu), tokens)
			if err != nil {
				t.Fatal(err)
			}
			for i, id := range tokens {
				for j := range cfg.Dim {
					if x.AtF64(i, j) != m.TokEmb.AtF64(id, j) {
						t.Fatalf("incorrect token %d", id)
					}
				}
			}
			opt := nn.NewAdamW(m.Params(), 0.001, 0.01)
			for step := range 2 {
				tape, loss := llamaTrainingPass(t, cpu, m, tokens, targets)
				ref, want := llamaTrainingPass(t, backend.Reference(), m, tokens, targets)
				if loss.AtF64() != want.AtF64() || math.IsInf(loss.AtF64(), 0) {
					t.Fatalf("step %d loss %g want %g", step, loss.AtF64(), want.AtF64())
				}
				for i, p := range m.Params() {
					got, w := tape.Grad(p), ref.Grad(p)
					if p.Dtype() != dt || got == nil || w == nil || !got.Shape().Equal(p.Shape()) || got.Dtype() != dt {
						t.Fatalf("parameter %d gradient", i)
					}
					for j, v := range got.Storage().U16()[:p.Numel()] {
						if v != w.Storage().U16()[j] {
							t.Fatalf("step %d gradient %d[%d] got %x want %x", step, i, j, v, w.Storage().U16()[j])
						}
					}
				}
				before := slices.Clone(m.Out.Storage().U16()[:m.Out.Numel()])
				if err = opt.Step(tape.Grad); err != nil {
					t.Fatal(err)
				}
				if slices.Equal(before, m.Out.Storage().U16()[:m.Out.Numel()]) {
					t.Fatal("AdamW left output projection unchanged")
				}
			}
		})
	}
}

func BenchmarkLlamaHalfTraining(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
		for _, size := range [][4]int{{32, 64, 2048, 1}, {128, 128, 4096, 2}} {
			rows, dim, vocab, layers := size[0], size[1], size[2], size[3]
			cfg := nlp.LlamaConfig{Vocab: vocab, Ctx: rows, Dim: dim, Heads: 4, KVHeads: 2, Hidden: 3 * dim, Layers: layers, Eps: 1e-5}
			label := fmt.Sprintf("%s-%dx%dx%dx%d", dt, rows, dim, vocab, layers)
			build := func() *nlp.Llama {
				m, err := nlp.NewLlamaWithDtype(cfg, 37, dt)
				if err != nil {
					b.Fatal(err)
				}
				return m
			}
			b.Run("Init-"+label, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					build()
				}
			})
			m := build()
			for i, p := range m.Params() {
				if p.Ndim() == 1 {
					continue
				}
				data := tensor.New(tensor.F32, p.Shape())
				for j := range p.Numel() {
					data.Storage().F32()[j] = float32((73*j+11*i)%251-125) / 2048
				}
				copy(p.Storage().U16(), data.Cast(dt).Storage().U16()[:p.Numel()])
			}
			tokens := make([]int, rows)
			targets := tensor.New(tensor.F64, tensor.Shape{rows})
			for i := range rows {
				tokens[i] = (i*73 + 11) % vocab
				targets.SetF64(float64(((i+1)*73+11)%vocab), i)
			}
			b.Run("Train-"+label, func(b *testing.B) {
				llamaTrainingPass(b, cpu, m, tokens, targets)
				b.ReportAllocs()
				for b.Loop() {
					llamaTrainingPass(b, cpu, m, tokens, targets)
				}
			})
		}
	}
}
