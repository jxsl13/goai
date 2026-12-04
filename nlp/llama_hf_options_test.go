package nlp_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

func ExampleLlamaHFOptions() {
	weights, _, err := safetensors.LoadFile("testdata/llama_hf.safetensors")
	if err != nil {
		panic(err)
	}
	model, err := nlp.LlamaFromHFWithOptions(weights, nlp.LlamaConfig{Heads: 2, KVHeads: 2, Ctx: 32}, nlp.LlamaHFOptions{
		Dtype: tensor.F32, KeepProjectionLayout: true,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(model.Out.Dtype(), model.Out.IsContiguous())
	// Output: f32 false
}

func TestLlamaHFParameterLayouts(t *testing.T) {
	cfg := nlp.LlamaConfig{Heads: 4, KVHeads: 2, Ctx: 32, Eps: 1e-5, RopeBase: 10000}
	for _, sourceType := range []tensor.Dtype{tensor.F16, tensor.BF16, tensor.F32, tensor.F64} {
		t.Run(sourceType.String(), func(t *testing.T) {
			ts, _, err := safetensors.LoadFile("testdata/llama_hf_gqa.safetensors")
			if err != nil {
				t.Fatal(err)
			}
			for name, v := range ts {
				ts[name] = v.Cast(sourceType)
			}
			delete(ts, "lm_head.weight")
			const key = "model.layers.0.self_attn.q_proj.weight"
			q := ts[key]
			rows, cols := q.Shape()[0], q.Shape()[1]
			padded := tensor.New(sourceType, tensor.Shape{rows + 2, cols + 3})
			view, err := padded.Slice(0, 1, 1+rows)
			if err != nil {
				t.Fatal(err)
			}
			view, err = view.Slice(1, 2, 2+cols)
			if err != nil {
				t.Fatal(err)
			}
			for i := range rows {
				for j := range cols {
					view.SetF64(q.AtF64(i, j), i, j)
				}
			}
			ts[key] = view
			ts["model.layers.0.self_attn.q_proj.bias"] = tensor.Ones(sourceType, tensor.Shape{rows})
			ts["model.layers.0.self_attn.q_norm.weight"] = tensor.Ones(sourceType, tensor.Shape{cols / cfg.Heads})
			legacy, err := nlp.LlamaFromHF(ts, cfg)
			if err != nil {
				t.Fatal(err)
			}
			for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
				for _, keep := range []bool{false, true} {
					model, err := nlp.LlamaFromHFWithOptions(ts, cfg, nlp.LlamaHFOptions{Dtype: dt, KeepProjectionLayout: keep})
					if err != nil {
						t.Fatal(err)
					}
					got, want := model.Params(), legacy.Params()
					if model.Config != legacy.Config || len(got) != len(want) {
						t.Fatal("model geometry or parameter count changed")
					}
					for i, v := range got {
						if v.Dtype() != dt || !v.Shape().Equal(want[i].Shape()) {
							t.Fatalf("parameter %d has %s %v", i, v.Dtype(), v.Shape())
						}
						for j := range v.Numel() {
							ij := tensor.Unravel(j, v.Shape())
							x := want[i].AtF64(ij...)
							if dt == tensor.F32 {
								x = float64(float32(x))
							}
							if v.AtF64(ij...) != x {
								t.Fatalf("parameter %d at %v differs", i, ij)
							}
						}
					}
					if model.Blocks[0].Wq.IsContiguous() == keep {
						t.Fatalf("wrong projection layout, keep=%t", keep)
					}
					if model.Out.Storage() == model.TokEmb.Storage() || model.Blocks[0].Wq.Storage() == view.Storage() {
						t.Fatal("loader aliased a checkpoint or tied-head input")
					}
					x := model.Blocks[0].Wq.AtF64(0, 0)
					v := view.AtF64(0, 0)
					view.SetF64(v+1, 0, 0)
					if model.Blocks[0].Wq.AtF64(0, 0) != x {
						t.Fatal("checkpoint mutation changed model")
					}
					view.SetF64(v, 0, 0)
				}
			}
		})
	}
}

func TestLlamaHFLayoutForwardAndGradients(t *testing.T) {
	ts, _, err := safetensors.LoadFile("testdata/llama_hf_gqa.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	cfg := nlp.LlamaConfig{Heads: 4, KVHeads: 2, Ctx: 32, Eps: 1e-5, RopeBase: 10000}
	var outputs [][]*tensor.Tensor
	for _, keep := range []bool{false, true} {
		m, err := nlp.LlamaFromHFWithOptions(ts, cfg, nlp.LlamaHFOptions{Dtype: tensor.F32, KeepProjectionLayout: keep})
		if err != nil {
			t.Fatal(err)
		}
		tape := autograd.NewTapeOn(backend.Reference())
		y, err := m.Forward(tape.Context(), []int{1, 4, 7, 2})
		if err != nil {
			t.Fatal(err)
		}
		if err := tape.BackwardGrad(y, tensor.OnesLike(y)); err != nil {
			t.Fatal(err)
		}
		out := []*tensor.Tensor{y}
		for _, p := range m.Params() {
			g := tape.Grad(p)
			if g == nil || !g.Shape().Equal(p.Shape()) {
				t.Fatal("missing or malformed parameter gradient")
			}
			out = append(out, g)
		}
		outputs = append(outputs, out)
	}
	for i, a := range outputs[0] {
		b := outputs[1][i]
		for j := range a.Numel() {
			ij := tensor.Unravel(j, a.Shape())
			if math.Float64bits(a.AtF64(ij...)) != math.Float64bits(b.AtF64(ij...)) {
				t.Fatalf("output %d differs at %v", i, ij)
			}
		}
	}
}

func TestLlamaHFLayoutRejectsMalformedProjection(t *testing.T) {
	ts, _, err := safetensors.LoadFile("testdata/llama_hf.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	cfg := nlp.LlamaConfig{Heads: 2, KVHeads: 2}
	if _, err := nlp.LlamaFromHFWithOptions(ts, cfg, nlp.LlamaHFOptions{Dtype: tensor.BF16}); err == nil {
		t.Fatal("accepted an unsupported parameter dtype")
	}
	for _, key := range []string{"model.layers.0.mlp.gate_proj.weight", "lm_head.weight"} {
		saved := ts[key]
		ts[key] = tensor.New(tensor.F32, tensor.Shape{4})
		for _, o := range []nlp.LlamaHFOptions{{}, {Dtype: tensor.F32}, {Dtype: tensor.F32, KeepProjectionLayout: true}} {
			if _, err := nlp.LlamaFromHFWithOptions(ts, cfg, o); err == nil {
				t.Fatalf("accepted rank-one %s", key)
			}
		}
		ts[key] = saved
	}
}

func TestLlamaHFExplicitOutputWeights(t *testing.T) {
	ts, _, err := safetensors.LoadFile("testdata/llama_hf.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	head := tensor.New(tensor.F32, ts["model.embed_tokens.weight"].Shape())
	head.SetF64(123.25, 2, 1)
	ts["lm_head.weight"] = head
	m, err := nlp.LlamaFromHFWithOptions(ts, nlp.LlamaConfig{Heads: 2, KVHeads: 2}, nlp.LlamaHFOptions{Dtype: tensor.F32, KeepProjectionLayout: true})
	if err != nil {
		t.Fatal(err)
	}
	head.SetF64(0, 2, 1)
	if m.Out.AtF64(1, 2) != 123.25 || m.Out.Storage() == m.TokEmb.Storage() {
		t.Fatal("explicit output weight was lost or aliased")
	}
}
