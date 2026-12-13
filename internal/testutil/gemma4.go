package testutil

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Gemma4Fixture builds a compact dense or routed GGUF with the checkpoint head widths.
func Gemma4Fixture(t testing.TB, routed bool) *gguf.RawFileHandle {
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
