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
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func ExampleApplyLoRALlama() {
	m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 4, KVHeads: 2, Layers: 3, Hidden: 32}, 11, tensor.F32)
	if err != nil {
		panic(err)
	}
	params, err := nlp.ApplyLoRALlama(m, 1, 4, 8, 7)
	if err != nil {
		panic(err)
	}
	batch, err := m.PrepareLoRA(nil, []int{1, 2, 7})
	if err != nil {
		panic(err)
	}
	s, err := batch.NewAdamWSession(nlp.DefaultGPTAdamWConfig(1e-3, 0.01))
	if err != nil {
		panic(err)
	}
	loss, err := s.Step(batch, tensor.FromFloat64(tensor.Shape{3}, []float64{-100, 7, 9}), nn.WithIgnoreIndex(-100))
	if err != nil {
		panic(err)
	}
	fmt.Println(len(params), loss.Numel())
	// Output: 16 1
}

func freshLoRA(t testing.TB, m *nlp.Llama, ctx *backend.Context, ids []int, labels *tensor.Tensor, params []*tensor.Tensor) (*tensor.Tensor, *autograd.Tape) {
	tape := autograd.NewTapeOn(ctx.Backend)
	rec := ctx.WithRecorder(tape)
	h, err := m.ForwardHidden(rec, ids)
	if err != nil {
		t.Fatal(err)
	}
	loss, err := nn.LinearCrossEntropy(rec, h, m.Out, labels, nn.WithIgnoreIndex(-100))
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.BackwardOnce(loss, params); err != nil {
		t.Fatal(err)
	}
	return loss, tape
}

func TestLlamaLoRA(t *testing.T) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	cfg := nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 32, Heads: 4, KVHeads: 2, Layers: 3, Hidden: 64, Eps: 1e-5}
	ids := []int{3, 5, 7, 1, 3, 7, 9}
	labels := tensor.FromFloat64(tensor.Shape{7}, []float64{-100, -100, -100, 3, 7, 9, 10})
	check := func(a, b *tensor.Tensor) {
		t.Helper()
		if a == nil || b == nil || !a.Shape().Equal(b.Shape()) || a.Dtype() != b.Dtype() {
			t.Fatal("missing or malformed tensor")
		}
		for i := range a.Numel() {
			idx := tensor.Unravel(i, a.Shape())
			if a.AtF64(idx...) != b.AtF64(idx...) {
				t.Fatalf("element %d got %g want %g", i, a.AtF64(idx...), b.AtF64(idx...))
			}
		}
	}
	for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		m, err := nlp.NewLlamaWithDtype(cfg, 5, dt)
		if err != nil {
			t.Fatal(err)
		}
		base := m.Params()
		saved := make([]*tensor.Tensor, len(base))
		for i, p := range base {
			saved[i] = p.Cast(dt)
		}
		initial, err := m.Forward(ctx, ids)
		if err != nil {
			t.Fatal(err)
		}
		ps, err := nlp.ApplyLoRALlama(m, 1, 4, 7.3, 17)
		if err != nil {
			t.Fatal(err)
		}
		if len(ps) != 16 || m.Blocks[0].LoRA != nil {
			t.Fatal("wrong layer selection")
		}
		y, err := m.Forward(ctx, ids)
		if err != nil {
			t.Fatal(err)
		}
		check(y, initial)
		batch, err := m.PrepareLoRA(ctx, ids)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(batch.Params(), ps) {
			t.Fatal("adapter order")
		}
		session, err := batch.NewAdamWSession(nlp.DefaultGPTAdamWConfig(0.005, 0.01))
		if err != nil {
			t.Fatal(err)
		}
		labels.SetF64(-100, 4)
		for step := range 3 {
			want, tape := freshLoRA(t, m, ctx, ids, labels, ps)
			loss, grads, err := batch.LossAndGrad(labels, nn.WithIgnoreIndex(-100))
			if err != nil {
				t.Fatal(err)
			}
			check(loss, want)
			for i, p := range ps {
				check(grads[i], tape.Grad(p))
			}
			got, err := session.Step(batch, labels, nn.WithIgnoreIndex(-100))
			if err != nil {
				t.Fatal(err)
			}
			check(got, want)
			if math.IsNaN(got.AtF64()) {
				t.Fatalf("step %d", step)
			}
		}
		for i, p := range base {
			check(p, saved[i])
		}
		trained, err := m.Forward(ctx, ids)
		if err != nil {
			t.Fatal(err)
		}
		if trained.AtF64(6, 0) == initial.AtF64(6, 0) {
			t.Fatalf("%v predictions unchanged", dt)
		}
		if dt != tensor.F32 {
			cache := m.NewCache()
			for i, id := range ids {
				row, err := m.DecodeStep(ctx, cache, id, i)
				if err != nil {
					t.Fatal(err)
				}
				for j := range cfg.Vocab {
					if math.Abs(row.AtF64(0, j)-trained.AtF64(i, j)) > 1e-10 {
						t.Fatalf("decode row %d col %d", i, j)
					}
				}
			}
		}
		for _, block := range m.Blocks {
			block.LoRA = nil
		}
		if _, _, err = batch.LossAndGrad(labels); err == nil {
			t.Fatal("stale batch")
		}
		detached, err := m.Forward(ctx, ids)
		if err != nil {
			t.Fatal(err)
		}
		check(detached, initial)
	}
}

func TestLlamaLoRAGuards(t *testing.T) {
	m, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 32, Ctx: 8, Dim: 16, Heads: 4, KVHeads: 1, Layers: 2, Hidden: 32}, 11)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = m.PrepareLoRA(nil, []int{1}); err == nil {
		t.Fatal("missing adapters")
	}
	for _, first := range []int{-1, 2} {
		if _, err = nlp.ApplyLoRALlama(m, first, 2, 4, 9); err == nil {
			t.Fatal("invalid block")
		}
	}
	if _, err = nlp.ApplyLoRALlama(m, 0, 8, 4, 9); err == nil || m.Blocks[0].LoRA != nil {
		t.Fatal("partially attached invalid rank")
	}
	if _, err = nlp.ApplyLoRALlama(m, 0, 2, 4, 9); err != nil {
		t.Fatal(err)
	}
	if _, err = nlp.ApplyLoRALlama(m, 0, 2, 4, 9); err == nil {
		t.Fatal("replaced existing adapters")
	}
	m.Out, _ = m.TokEmb.Transpose(0, 1)
	if _, err = m.PrepareLoRA(nil, []int{1}); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkLlamaLoRA(b *testing.B) {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(cpu)
	const rows, dim, vocab, layers = 128, 128, 4096, 6
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.BF16} {
		for _, first := range []int{3, 5} {
			for _, mode := range []string{"Fresh", "Prepare", "Reuse"} {
				b.Run(fmt.Sprintf("%s-%s-%d", mode, dt, first), func(b *testing.B) {
					m, err := nlp.NewLlamaWithDtype(nlp.LlamaConfig{Vocab: vocab, Ctx: rows, Dim: dim, Heads: 4, KVHeads: 2, Layers: layers, Hidden: 384, Eps: 1e-5}, 37, dt)
					if err != nil {
						b.Fatal(err)
					}
					fill := func(p *tensor.Tensor, i int) {
						if p.Ndim() == 1 {
							return
						}
						for j := range p.Numel() {
							p.SetF64(float64((73*j+11*i)%251-125)/2048, j/p.Shape()[1], j%p.Shape()[1])
						}
					}
					for i, p := range m.Params() {
						fill(p, i)
					}
					ps, err := nlp.ApplyLoRALlama(m, first, 8, 16, 42)
					if err != nil {
						b.Fatal(err)
					}
					for i, p := range ps {
						fill(p, i+100)
					}
					ids := make([]int, rows)
					labels := tensor.New(tensor.F64, tensor.Shape{rows})
					for i := range rows {
						ids[i] = (73*i + 11) % vocab
						id := ((i+1)*73 + 11) % vocab
						if i < rows-16 {
							id = -100
						}
						labels.SetF64(float64(id), i)
					}
					batch, err := m.PrepareLoRA(ctx, ids)
					if err != nil {
						b.Fatal(err)
					}
					cfg := nlp.DefaultGPTAdamWConfig(1e-3, 0.01)
					cfg.Eps = 1e-4
					session, err := batch.NewAdamWSession(cfg)
					if err != nil {
						b.Fatal(err)
					}
					var update func(nn.GradFn) error
					if dt == tensor.F32 {
						opt := nn.NewAdamWF32(ps, cfg.LR, cfg.WeightDecay)
						opt.Eps = cfg.Eps
						update = opt.Step
					} else {
						opt := nn.NewAdamW(ps, cfg.LR, cfg.WeightDecay)
						opt.Eps = cfg.Eps
						update = opt.Step
					}
					step := func() {
						switch mode {
						case "Prepare":
							_, err = m.PrepareLoRA(ctx, ids)
						case "Fresh":
							_, tape := freshLoRA(b, m, ctx, ids, labels, ps)
							err = update(tape.Grad)
						case "Reuse":
							_, err = session.Step(batch, labels, nn.WithIgnoreIndex(-100))
						}
						if err != nil {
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

func TestLlamaLoRAConversion(t *testing.T) {
	cfg := nlp.LlamaConfig{Vocab: 64, Ctx: 8, Dim: 32, Heads: 4, KVHeads: 2, Layers: 2, Hidden: 64, Eps: 1e-5}
	m, _ := nlp.NewLlama(cfg, 13)
	control, _ := nlp.NewLlama(cfg, 13)
	ps, err := nlp.ApplyLoRALlama(m, 1, 4, 6, 42)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range ps {
		for j := range p.Numel() {
			p.Storage().F64()[j] = float64((j+3*i)%11-5) / 16
		}
	}
	block := control.Blocks[1]
	for n, w := range []*tensor.Tensor{block.Wq, block.Wk, block.Wv, block.Wo} {
		for i := range w.Shape()[0] {
			for j := range w.Shape()[1] {
				var delta float64
				for r := range 4 {
					delta += ps[2*n].AtF64(i, r) * ps[2*n+1].AtF64(r, j)
				}
				w.SetF64(w.AtF64(i, j)+1.5*delta, i, j)
			}
		}
	}
	meta, ts := nlp.LlamaToGGUF(m)
	loaded, err := nlp.LlamaFromGGUF(meta, ts)
	if err != nil {
		t.Fatal(err)
	}
	expected := control.Params()
	for i, p := range loaded.Params() {
		if !slices.Equal(p.Storage().F64(), expected[i].Storage().F64()) {
			t.Fatalf("GGUF parameter %d", i)
		}
	}
	q, err := nlp.QuantizeLlama(m, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	ref, err := nlp.QuantizeLlama(control, gguf.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	a, b := q.Blocks[1], ref.Blocks[1]
	for i, pair := range [][2]*nn.QuantLinear{{a.Wq, b.Wq}, {a.Wk, b.Wk}, {a.Wv, b.Wv}, {a.Wo, b.Wo}} {
		if !slices.Equal(pair[0].Weight, pair[1].Weight) {
			t.Fatalf("quantized projection %d", i)
		}
	}
	m.Blocks[1].LoRA = nil
	original, _ := nlp.NewLlama(cfg, 13)
	unmodified := original.Params()
	for i, p := range m.Params() {
		if !slices.Equal(p.Storage().F64(), unmodified[i].Storage().F64()) {
			t.Fatalf("conversion mutated base %d", i)
		}
	}
}
