package testutil

import (
	"fmt"
	"io"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// DeepSeekV4Fixture is the geometry of the synthetic checkpoint written by
// [EncodeDeepSeekV4GGUF]. Its layers cover every attention form: a window of
// 16 positions alone, with overlapping blocks of 4 positions of which a query
// reads 8, and with blocks of 128 positions. The experts of layer 0 depend on
// the token only. The keys are as wide as in the real model. With fewer
// indexer heads, several blocks can have a score of zero, and the selection
// between them would be arbitrary.
var DeepSeekV4Fixture = struct {
	Vocab, Dim, Layers, Heads, HeadDim, RopeDim int
	QueryRank, Window, Groups, OutputRank       int
	IndexHeads, IndexDim, IndexBlocks           int
	Streams, SinkhornSteps, HashLayers          int
	Experts, TopK, Hidden, Context, YaRNContext int
	Ratios                                      []int
}{
	Vocab: 64, Dim: 64, Layers: 5, Heads: 4, HeadDim: 512, RopeDim: 64,
	QueryRank: 32, Window: 16, Groups: 2, OutputRank: 32,
	IndexHeads: 16, IndexDim: 128, IndexBlocks: 8,
	Streams: 4, SinkhornSteps: 20, HashLayers: 1,
	Experts: 16, TopK: 6, Hidden: 32, Context: 1024, YaRNContext: 64,
	Ratios: []int{0, 4, 128, 4, 0},
}

// EncodeDeepSeekV4GGUF writes a deterministic checkpoint with
// general.architecture "deepseek4" and the [DeepSeekV4Fixture] geometry to w.
// llama.cpp can load it. The matrices have the formats of the released files if
// quantized is set and are F32 otherwise, which allows an exact comparison.
func EncodeDeepSeekV4GGUF(w io.Writer, quantized bool) error {
	c := DeepSeekV4Fixture
	wide := c.Streams * c.Dim
	mixes := (2 + c.Streams) * c.Streams
	ts := map[string]*tensor.Tensor{}
	formats := map[string]gguf.QuantType{}
	seed := 0.0
	fill := func(name string, scale, offset float64, shape ...int) {
		seed += 1.37
		data := make([]float32, tensor.Shape(shape).Numel())
		for i := range data {
			data[i] = float32(offset + scale*math.Sin(seed+0.91*float64(i)+0.013*float64(i*i%97)))
		}
		ts[name] = tensor.FromFloat32(tensor.Shape(shape), data)
	}
	matrix := func(name string, format gguf.QuantType, scale float64, shape ...int) {
		fill(name, scale, 0, shape...)
		if quantized {
			formats[name] = format
		}
	}
	matrix("token_embd.weight", gguf.BF16, 0.5, c.Vocab, c.Dim)
	matrix("output.weight", gguf.Q8_0, 0.3, c.Vocab, c.Dim)
	fill("output_norm.weight", 0.2, 1, c.Dim)
	fill("output_hc_fn.weight", 0.2, 0, c.Streams, wide)
	fill("output_hc_base.weight", 0.5, 0, c.Streams)
	fill("output_hc_scale.weight", 0.1, 0.8, 1)
	for l, ratio := range c.Ratios {
		p := fmt.Sprintf("blk.%d.", l)
		for _, part := range []string{"hc_attn_", "hc_ffn_"} {
			fill(p+part+"fn.weight", 0.2, 0, mixes, wide)
			fill(p+part+"base.weight", 0.8, 0, mixes)
			fill(p+part+"scale.weight", 0.2, 0.8, 3)
		}
		fill(p+"attn_norm.weight", 0.2, 1, c.Dim)
		fill(p+"attn_sinks.weight", 0.5, 0, c.Heads)
		matrix(p+"attn_q_a.weight", gguf.BF16, 0.3, c.QueryRank, c.Dim)
		fill(p+"attn_q_a_norm.weight", 0.2, 1, c.QueryRank)
		matrix(p+"attn_q_b.weight", gguf.Q8_0, 0.3, c.Heads*c.HeadDim, c.QueryRank)
		matrix(p+"attn_kv.weight", gguf.Q8_0, 0.3, c.HeadDim, c.Dim)
		fill(p+"attn_kv_a_norm.weight", 0.2, 1, c.HeadDim)
		matrix(p+"attn_output_a.weight", gguf.Q8_0, 0.2, c.Groups*c.OutputRank, c.Heads/c.Groups*c.HeadDim)
		matrix(p+"attn_output_b.weight", gguf.Q8_0, 0.2, c.Dim, c.Groups*c.OutputRank)
		compressor := func(p string, dim int) {
			width := dim
			if ratio == 4 {
				width = 2 * dim
			}
			matrix(p+"kv.weight", gguf.Q8_0, 0.3, width, c.Dim)
			matrix(p+"gate.weight", gguf.Q8_0, 0.3, width, c.Dim)
			fill(p+"ape.weight", 0.5, 0, ratio, width)
			fill(p+"norm.weight", 0.2, 1, dim)
		}
		if ratio != 0 {
			compressor(p+"attn_compressor_", c.HeadDim)
		}
		if ratio == 4 {
			compressor(p+"indexer_compressor_", c.IndexDim)
			matrix(p+"indexer.attn_q_b.weight", gguf.Q8_0, 0.3, c.IndexHeads*c.IndexDim, c.QueryRank)
			fill(p+"indexer.proj.weight", 0.3, 0.1, c.IndexHeads, c.Dim)
		}

		fill(p+"ffn_norm.weight", 0.2, 1, c.Dim)
		matrix(p+"ffn_gate_inp.weight", gguf.BF16, 0.17, c.Experts, c.Dim)
		if l < c.HashLayers {
			routes := make([]float32, c.Vocab*c.TopK)
			for i := range routes {
				token, slot := i/c.TopK, i%c.TopK
				routes[i] = float32((token*5 + slot*3) % c.Experts)
			}
			ts[p+"ffn_gate_tid2eid.weight"] = tensor.FromFloat32(tensor.Shape{c.Vocab, c.TopK}, routes)
			formats[p+"ffn_gate_tid2eid.weight"] = gguf.I32
		} else {
			fill(p+"exp_probs_b.bias", 0.1, 0, c.Experts)
		}
		// Some activations of these experts exceed the limit of 0.6.
		matrix(p+"ffn_gate_exps.weight", gguf.MXFP4, 0.2, c.Experts, c.Hidden, c.Dim)
		matrix(p+"ffn_up_exps.weight", gguf.MXFP4, 0.2, c.Experts, c.Hidden, c.Dim)
		matrix(p+"ffn_down_exps.weight", gguf.MXFP4, 0.2, c.Experts, c.Dim, c.Hidden)
		matrix(p+"ffn_gate_shexp.weight", gguf.Q8_0, 0.2, c.Hidden, c.Dim)
		matrix(p+"ffn_up_shexp.weight", gguf.Q8_0, 0.2, c.Hidden, c.Dim)
		matrix(p+"ffn_down_shexp.weight", gguf.Q8_0, 0.2, c.Dim, c.Hidden)
	}

	u := func(v int) uint32 { return uint32(v) }
	// Released files list one ratio more than they have layers.
	ratios, clamp, sharedClamp := []any{}, []any{}, []any{}
	for _, ratio := range append(c.Ratios[:c.Layers:c.Layers], 0) {
		ratios = append(ratios, u(ratio))
	}
	for range c.Layers {
		clamp, sharedClamp = append(clamp, float32(0.6)), append(sharedClamp, float32(0.4))
	}
	tokens, kinds := make([]any, c.Vocab), make([]any, c.Vocab)
	for i := range tokens {
		tokens[i], kinds[i] = string(rune('0'+i)), int32(1)
	}
	meta := map[string]any{"general.architecture": "deepseek4",
		"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "joyai-llm", "tokenizer.ggml.tokens": tokens,
		"tokenizer.ggml.token_type": kinds, "tokenizer.ggml.merges": []any{"0 1"}, "tokenizer.ggml.eos_token_id": u(c.Vocab - 1)}
	for key, v := range map[string]any{
		"block_count": u(c.Layers), "context_length": u(c.Context), "embedding_length": u(c.Dim),
		"attention.head_count": u(c.Heads), "attention.head_count_kv": u(1),
		"attention.key_length": u(c.HeadDim), "attention.value_length": u(c.HeadDim),
		"attention.layer_norm_rms_epsilon": float32(1e-6), "attention.q_lora_rank": u(c.QueryRank),
		"attention.sliding_window": u(c.Window), "attention.output_group_count": u(c.Groups),
		"attention.output_lora_rank": u(c.OutputRank), "attention.compress_ratios": ratios,
		"attention.compress_rope_freq_base": float32(160000),
		"attention.indexer.head_count":      u(c.IndexHeads), "attention.indexer.key_length": u(c.IndexDim),
		"attention.indexer.top_k": u(c.IndexBlocks),
		"rope.dimension_count":    u(c.RopeDim), "rope.freq_base": float32(10000),
		"rope.scaling.type": "yarn", "rope.scaling.factor": float32(16),
		"rope.scaling.original_context_length": u(c.YaRNContext),
		"rope.scaling.yarn_beta_fast":          float32(32), "rope.scaling.yarn_beta_slow": float32(1),
		"hyper_connection.count": u(c.Streams), "hyper_connection.sinkhorn_iterations": u(c.SinkhornSteps),
		"hyper_connection.epsilon": float32(1e-6), "hash_layer_count": u(c.HashLayers),
		"expert_count": u(c.Experts), "expert_used_count": u(c.TopK), "expert_feed_forward_length": u(c.Hidden),
		"expert_shared_count": u(1), "expert_weights_scale": float32(1.5), "expert_weights_norm": true,
		"expert_gating_func": u(4), "swiglu_clamp_exp": clamp, "swiglu_clamp_shexp": sharedClamp,
	} {
		meta["deepseek4."+key] = v
	}
	return gguf.WriteQuantized(w, &gguf.File{Version: 3, Metadata: meta, Tensors: ts}, formats)
}
