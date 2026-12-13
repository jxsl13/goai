package nlp

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func gemma4Fixture(t *testing.T, routed bool) *gguf.RawFileHandle {
	t.Helper()
	meta := map[string]any{
		"general.architecture":                    "gemma4",
		"gemma4.block_count":                      uint32(2),
		"gemma4.embedding_length":                 uint32(32),
		"gemma4.context_length":                   uint32(8),
		"gemma4.feed_forward_length":              uint32(32),
		"gemma4.attention.head_count":             uint32(2),
		"gemma4.attention.head_count_kv":          []any{uint32(2), uint32(1)},
		"gemma4.attention.key_length":             uint32(512),
		"gemma4.attention.key_length_swa":         uint32(256),
		"gemma4.attention.value_length":           uint32(512),
		"gemma4.attention.value_length_swa":       uint32(256),
		"gemma4.attention.sliding_window":         uint32(2),
		"gemma4.attention.sliding_window_pattern": []any{true, false},
		"gemma4.rope.dimension_count":             uint32(512),
		"gemma4.rope.dimension_count_swa":         uint32(256),
		"gemma4.final_logit_softcapping":          float32(0.75),
	}
	if routed {
		meta["gemma4.expert_count"] = uint32(4)
		meta["gemma4.expert_used_count"] = uint32(2)
		meta["gemma4.expert_feed_forward_length"] = uint32(32)
	}
	ts := make(map[string]gguf.QuantTensor)
	add := func(name string, shape tensor.Shape, qt gguf.QuantType, data []float32) {
		t.Helper()
		w, err := gguf.Quantize(tensor.WrapFloat32(shape, data), qt)
		if err != nil {
			t.Fatal(err)
		}
		ts[name] = gguf.QuantTensor{Shape: shape, GGType: uint32(qt), Data: w}
	}
	rng := rand.New(rand.NewPCG(1790, 4))
	projection := func(name string, shape tensor.Shape, qt gguf.QuantType) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = (2*rng.Float32() - 1) / float32(math.Sqrt(float64(shape[len(shape)-1])))
		}
		add(name, shape, qt, v)
	}
	vector := func(name string, n int, value float32) {
		data := make([]float32, n)
		for i := range data {
			data[i] = value
		}
		add(name, tensor.Shape{n}, gguf.F32, data)
	}
	projection("token_embd.weight", tensor.Shape{16, 32}, gguf.Q8_0)
	vector("output_norm.weight", 32, 1)
	freqs := make([]float32, 256)
	for i := range freqs {
		freqs[i] = 1
		if i >= 64 {
			freqs[i] = 1e30
		}
	}
	add("rope_freqs.weight", tensor.Shape{256}, gguf.F32, freqs)
	for i, p := range []string{"blk.0.", "blk.1."} {
		headWidth := []int{256, 512}[i]
		projection(p+"attn_q.weight", tensor.Shape{2 * headWidth, 32}, gguf.Q8_0)
		projection(p+"attn_k.weight", tensor.Shape{512, 32}, gguf.Q8_0)
		if i == 0 {
			projection(p+"attn_v.weight", tensor.Shape{512, 32}, gguf.Q8_0)
		}
		projection(p+"attn_output.weight", tensor.Shape{32, 2 * headWidth}, gguf.Q8_0)
		for _, name := range []string{"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"} {
			projection(p+name, tensor.Shape{32, 32}, gguf.Q8_0)
		}
		for _, name := range []string{"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"} {
			vector(p+name, 32, 1)
		}
		vector(p+"attn_q_norm.weight", headWidth, 0.9)
		vector(p+"attn_k_norm.weight", headWidth, 0.8)
		vector(p+"layer_output_scale.weight", 1, 0.7)
		if routed {
			projection(p+"ffn_gate_inp.weight", tensor.Shape{4, 32}, gguf.F32)
			projection(p+"ffn_gate_up_exps.weight", tensor.Shape{4, 64, 32}, gguf.Q8_0)
			projection(p+"ffn_down_exps.weight", tensor.Shape{4, 32, 32}, gguf.Q5_1)
			vector(p+"ffn_gate_inp.scale", 32, 0.6)
			add(p+"ffn_down_exps.scale", tensor.Shape{4}, gguf.F32, []float32{0.25, 0.5, 1, 2})
			for _, name := range []string{"pre_ffw_norm_2.weight", "post_ffw_norm_1.weight", "post_ffw_norm_2.weight"} {
				vector(p+name, 32, 1)
			}
		}
	}
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: meta, Tensors: ts}}
}

func TestQuantGemma4Decode(t *testing.T) {
	for _, name := range []string{"dense", "routed"} {
		t.Run(name, func(t *testing.T) {
			raw := gemma4Fixture(t, name == "routed")
			model, err := QuantModelFromGGUF(raw)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = model.Close() })
			m := model.(*quantGemma4)
			if m.layers[0].attention.width != 256 || m.layers[1].attention.width != 512 || m.layers[1].v != nil {
				t.Fatal("incorrect local and global attention geometry")
			}
			if m.layers[1].attention.frequencies[64] >= 1e-29 {
				t.Fatal("global RoPE frequency divisor was ignored")
			}
			if &m.embedding.Data[0] != &m.output.Weight[0] {
				t.Fatal("LM head must borrow the tied embedding bytes")
			}

			ctx := backend.NewContext().WithBackend(backend.Reference())
			prompt := []int{3, 5, 1, 9}
			full, prefill := m.newDecode(), m.newDecode()
			var want, got *tensor.Tensor
			for i, token := range prompt {
				want, err = m.decode(ctx, full, token, true)
				if err != nil {
					t.Fatal(err)
				}
				got, err = m.decode(ctx, prefill, token, i == len(prompt)-1)
				if err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(gemma4Data(want), gemma4Data(got)) {
				t.Fatal("cache-only prefill changed the logits")
			}
			batched := m.newDecode()
			if err := m.prefill(ctx, batched, new(gemma4Prefill), prompt[:2]); err != nil {
				t.Fatal(err)
			}
			for i := 2; i < len(prompt); i++ {
				got, err = m.decode(ctx, batched, prompt[i], i == len(prompt)-1)
				if err != nil {
					t.Fatal(err)
				}
			}
			for i, v := range gemma4Data(got) {
				if delta := float64(v - gemma4Data(want)[i]); math.IsNaN(delta) || math.Abs(delta) > 2e-6 {
					t.Fatalf("batched prefill logit %d differs by %g", i, delta)
				}
			}
			local, global := prefill.cache[0], prefill.cache[1]
			if len(local.key) != 2*512 || len(local.value) != len(local.key) ||
				len(global.key) != len(prompt)*512 || len(global.value) != len(global.key) {
				t.Fatal("local cache must retain two rows while global cache grows")
			}
			if slices.Equal(global.key, global.value) {
				t.Fatal("shared K/V projection must apply different transforms")
			}
			for _, v := range gemma4Data(got) {
				if math.IsNaN(float64(v)) || math.Abs(float64(v)) > m.logitCap {
					t.Fatalf("invalid softcapped logit %g", v)
				}
			}
			out, err := model.Generate(prompt, 1, Greedy())
			if err != nil {
				t.Fatal(err)
			}
			if len(out) != len(prompt)+1 || out[len(prompt)] != sampleToken(Greedy(), want, prompt) {
				t.Fatalf("unexpected greedy result %v", out)
			}
		})
	}
}

func TestQuantGemma4RejectsMalformedExperts(t *testing.T) {
	raw := gemma4Fixture(t, true)
	bank := raw.Tensors["blk.0.ffn_gate_up_exps.weight"]
	bank.Data = bank.Data[:len(bank.Data)-1]
	raw.Tensors["blk.0.ffn_gate_up_exps.weight"] = bank
	if _, err := QuantModelFromGGUF(raw); err == nil {
		t.Fatal("truncated fused expert bank was accepted")
	}
}
