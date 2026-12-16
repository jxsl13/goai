package testutil

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// GemmaEmbeddingFixture constructs a small local/global encoder with
// grouped attention and a window short enough to exercise both edges.
func GemmaEmbeddingFixture() *gguf.RawFileHandle {
	const width, dim, hidden = 64, 128, 256
	meta := map[string]any{
		"general.architecture":                             "gemma-embedding",
		"gemma-embedding.context_length":                   uint32(128),
		"gemma-embedding.block_count":                      uint32(2),
		"gemma-embedding.embedding_length":                 uint32(dim),
		"gemma-embedding.feed_forward_length":              uint32(hidden),
		"gemma-embedding.attention.head_count":             uint32(2),
		"gemma-embedding.attention.head_count_kv":          uint32(1),
		"gemma-embedding.attention.key_length":             uint32(width),
		"gemma-embedding.attention.value_length":           uint32(width),
		"gemma-embedding.attention.sliding_window":         uint32(16),
		"gemma-embedding.attention.sliding_window_pattern": []any{true, false},
	}
	ts := make(map[string]gguf.QuantTensor)
	rng := rand.New(rand.NewPCG(1877, 3))
	add := func(name string, shape tensor.Shape, qt gguf.QuantType) {
		t := tensor.New(tensor.F32, shape)
		for i := range t.Numel() {
			v := float32(1)
			if len(shape) == 2 {
				v = (2*rng.Float32() - 1) / float32(math.Sqrt(float64(shape[1])))
			}
			t.Storage().F32()[i] = v
		}
		data, err := gguf.Quantize(t, qt)
		if err != nil {
			panic(err)
		}
		ts[name] = gguf.QuantTensor{Shape: shape, GGType: uint32(qt), Data: data}
	}
	add("token_embd.weight", tensor.Shape{32, dim}, gguf.Q4_0)
	add("output_norm.weight", tensor.Shape{dim}, gguf.F32)
	for layer := range 2 {
		p := fmt.Sprintf("blk.%d.", layer)
		for _, key := range []string{"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"} {
			add(p+key+".weight", tensor.Shape{dim}, gguf.F32)
		}
		for _, key := range []string{"attn_q_norm", "attn_k_norm"} {
			add(p+key+".weight", tensor.Shape{width}, gguf.F32)
		}
		for _, key := range []string{"attn_q", "attn_output"} {
			add(p+key+".weight", tensor.Shape{dim, dim}, gguf.Q4_0)
		}
		for _, key := range []string{"attn_k", "attn_v"} {
			add(p+key+".weight", tensor.Shape{width, dim}, gguf.Q4_0)
		}
		for _, key := range []string{"ffn_gate", "ffn_up"} {
			add(p+key+".weight", tensor.Shape{hidden, dim}, gguf.Q4_0)
		}
		add(p+"ffn_down.weight", tensor.Shape{dim, hidden}, gguf.Q4_0)
	}
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: meta, Tensors: ts}}
}
