package testutil

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Qwen4Fixture is the geometry of the synthetic checkpoint written by
// [WriteQwen4GGUF]: a routed Qwen4 decoder with four residual streams, n-gram
// embeddings in layer 1, and attention in layer 3 that selects four blocks of
// four positions. The heads are as wide as in the real model.
var Qwen4Fixture = struct {
	Vocab, Dim, Layers, Hidden, Experts, TopK   int
	Heads, KVHeads, HeadDim, RopeDim            int
	ConvKernel, KeyHeads, ValueHeads, StateDim  int
	Streams, StreamRank                         int
	IndexHeads, IndexDim, IndexBlock, IndexTopK int
	NGramLayer, NGramSize, NGramHeads, NGramDim int
	NGramKernel, NGramEOS, NGramRows, Context   int
}{
	Vocab: 64, Dim: 64, Layers: 4, Hidden: 32, Experts: 16, TopK: 8,
	Heads: 4, KVHeads: 2, HeadDim: 256, RopeDim: 64,
	ConvKernel: 4, KeyHeads: 1, ValueHeads: 2, StateDim: 128,
	Streams: 4, StreamRank: 32,
	IndexHeads: 4, IndexDim: 128, IndexBlock: 4, IndexTopK: 16,
	NGramLayer: 1, NGramSize: 3, NGramHeads: 1, NGramDim: 32,
	NGramKernel: 4, NGramEOS: 63, NGramRows: 97, Context: 256,
}

// WriteQwen4GGUF writes the checkpoint of [EncodeQwen4GGUF] to a temporary
// file and returns its path.
func WriteQwen4GGUF(t testing.TB) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen4.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := EncodeQwen4GGUF(f)
	if err := f.Close(); writeErr != nil || err != nil {
		t.Fatalf("write qwen4 GGUF: %v, close: %v", writeErr, err)
	}
	return path
}

// EncodeQwen4GGUF writes a deterministic checkpoint with general.architecture
// "qwen4exp" and the [Qwen4Fixture] geometry to w. It uses the packed layouts
// and formats of the released files, and llama.cpp can load it.
func EncodeQwen4GGUF(w io.Writer) error {
	c := Qwen4Fixture
	wide := c.Streams * c.Dim
	valueDim := c.ValueHeads * c.StateDim
	convDim := 2*c.KeyHeads*c.StateDim + valueDim
	ts := map[string]*tensor.Tensor{}
	formats := map[string]gguf.QuantType{}
	seed := 0.0
	fill := func(name string, scale, offset float64, shape ...int) {
		seed += 1.37
		n := 1
		for _, s := range shape {
			n *= s
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(offset + scale*math.Sin(seed+0.91*float64(i)+0.013*float64(i*i%97)))
		}
		ts[name] = tensor.FromFloat32(tensor.Shape(shape), data)
	}
	matrix := func(name string, format gguf.QuantType, scale float64, shape ...int) {
		fill(name, scale, 0, shape...)
		formats[name] = format
	}
	matrix("token_embd.weight", gguf.Q8_0, 0.5, c.Vocab, c.Dim)
	matrix("output.weight", gguf.Q8_0, 0.3, c.Vocab, c.Dim)
	fill("output_hc_norm.weight", 0.2, 1, wide)
	matrix("output_hc_down.weight", gguf.BF16, 0.2, c.StreamRank, wide)
	matrix("output_hc_up.weight", gguf.BF16, 0.6, wide, c.StreamRank)
	matrix("per_layer_token_embd.weight", gguf.Q8_0, 0.5, c.NGramHeads*(c.NGramSize-1)*c.NGramRows+3, c.NGramDim)
	for l := range c.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		for i, part := range []string{"hc_attn_", "hc_ffn_"} {
			format := []gguf.QuantType{gguf.Q8_0, gguf.BF16}[i]
			fill(p+part+"norm.weight", 0.2, 1, wide)
			matrix(p+part+"down_inject.weight", format, 0.3, c.StreamRank+c.Streams, wide)
			matrix(p+part+"up.weight", format, 0.6, wide, c.StreamRank)
		}
		matrix(p+"ffn_gate_exps.weight", gguf.Q8_0, 0.1, c.Experts, c.Hidden, c.Dim)
		matrix(p+"ffn_up_exps.weight", gguf.Q8_0, 0.1, c.Experts, c.Hidden, c.Dim)
		matrix(p+"ffn_down_exps.weight", gguf.Q8_0, 0.1, c.Experts, c.Dim, c.Hidden)
		fill(p+"ffn_gate_inp.weight", 0.17, 0, c.Experts, c.Dim)
		matrix(p+"ffn_gate_shexp.weight", gguf.Q8_0, 0.1, c.Hidden, c.Dim)
		matrix(p+"ffn_up_shexp.weight", gguf.Q8_0, 0.1, c.Hidden, c.Dim)
		matrix(p+"ffn_down_shexp.weight", gguf.Q8_0, 0.1, c.Dim, c.Hidden)
		fill(p+"ffn_gate_inp_shexp.weight", 0.12, 0, c.Dim)
		if l == c.NGramLayer {
			in := c.NGramHeads * (c.NGramSize - 1) * c.NGramDim
			matrix(p+"ple_key.weight", gguf.Q8_0, 0.3, wide, in)
			matrix(p+"ple_value.weight", gguf.Q8_0, 0.3, c.Dim, in)
			fill(p+"ple_norm_key.weight", 0.2, 1, wide)
			fill(p+"ple_norm_query.weight", 0.2, 1, wide)
			fill(p+"ple_norm_conv.weight", 0.2, 1, wide)
			matrix(p+"ple_conv1d.weight", gguf.BF16, 0.4, wide, c.NGramKernel)
		}
		if (l+1)%4 == 0 {
			matrix(p+"attn_q.weight", gguf.Q8_0, 0.25, 2*c.Heads*c.HeadDim, c.Dim)
			matrix(p+"attn_k.weight", gguf.Q8_0, 0.25, c.KVHeads*c.HeadDim, c.Dim)
			matrix(p+"attn_v.weight", gguf.Q8_0, 0.25, c.KVHeads*c.HeadDim, c.Dim)
			matrix(p+"attn_output.weight", gguf.Q8_0, 0.2, c.Dim, c.Heads*c.HeadDim)
			fill(p+"attn_q_norm.weight", 0.2, 1, c.HeadDim)
			fill(p+"attn_k_norm.weight", 0.2, 1, c.HeadDim)
			matrix(p+"indexer.q_proj.weight", gguf.Q8_0, 0.25, c.IndexHeads*c.IndexDim, c.Dim)
			matrix(p+"indexer.k_proj.weight", gguf.Q8_0, 0.25, c.IndexDim, c.Dim)
			fill(p+"indexer.q_norm.weight", 0.2, 1, c.IndexDim)
			fill(p+"indexer.k_norm.weight", 0.2, 1, c.IndexDim)
			continue
		}
		matrix(p+"attn_qkv_gate.weight", gguf.Q8_0, 0.25, convDim+valueDim, c.Dim)
		matrix(p+"ssm_beta_alpha.weight", gguf.BF16, 0.3, 2*c.ValueHeads, c.Dim)
		matrix(p+"ssm_out.weight", gguf.Q8_0, 0.15, c.Dim, valueDim)
		fill(p+"ssm_conv1d.weight", 0.4, 0, convDim, c.ConvKernel)
		fill(p+"ssm_dt.bias", 0.5, 0.2, c.ValueHeads)
		fill(p+"ssm_a", 0.4, -0.8, c.ValueHeads)
		fill(p+"ssm_norm.weight", 0.2, 1, c.StateDim)
	}

	u := func(v int) uint32 { return uint32(v) }
	ratios, recurrent := make([]any, c.Layers), make([]any, c.Layers)
	for l := range c.Layers {
		ratios[l], recurrent[l] = uint32(0), true
		if (l+1)%4 == 0 {
			ratios[l], recurrent[l] = u(c.IndexBlock), false
		}
	}
	heads := c.NGramHeads * (c.NGramSize - 1)
	offsets, sizes := make([]any, heads), make([]any, heads)
	for h := range heads {
		// A few rows of each range stay unused, as between the real primes.
		offsets[h], sizes[h] = uint64(h*c.NGramRows), uint64(c.NGramRows-h)
	}
	tokens, kinds := make([]any, c.Vocab), make([]any, c.Vocab)
	for i := range tokens {
		tokens[i], kinds[i] = string(rune('0'+i)), int32(1)
	}
	meta := map[string]any{"general.architecture": "qwen4exp",
		"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": tokens,
		"tokenizer.ggml.token_type": kinds, "tokenizer.ggml.merges": []any{"0 1"}, "tokenizer.ggml.eos_token_id": u(c.NGramEOS)}
	for key, v := range map[string]any{
		"block_count": u(c.Layers), "context_length": u(c.Context), "embedding_length": u(c.Dim),
		"attention.head_count": u(c.Heads), "attention.head_count_kv": u(c.KVHeads),
		"attention.key_length": u(c.HeadDim), "attention.value_length": u(c.HeadDim),
		"attention.layer_norm_rms_epsilon": float32(1e-6),
		"attention.compress_ratios":        ratios, "attention.recurrent_layers": recurrent,
		"attention.indexer.head_count": u(c.IndexHeads), "attention.indexer.key_length": u(c.IndexDim),
		"attention.indexer.top_k": u(c.IndexTopK), "full_attention_interval": u(4),
		"rope.dimension_count": u(c.RopeDim), "rope.freq_base": float32(10000),
		"rope.dimension_sections": []any{int32(11), int32(11), int32(10), int32(0)},
		"ssm.conv_kernel":         u(c.ConvKernel), "ssm.state_size": u(c.StateDim),
		"ssm.group_count": u(c.KeyHeads), "ssm.time_step_rank": u(c.ValueHeads), "ssm.inner_size": u(valueDim),
		"expert_count": u(c.Experts), "expert_used_count": u(c.TopK),
		"expert_feed_forward_length": u(c.Hidden), "expert_shared_feed_forward_length": u(c.Hidden),
		"hyper_connection.count": u(c.Streams), "hyper_connection.low_rank": u(c.StreamRank),
		"embedding_length_per_layer_input": u(c.NGramDim),
		"ple.layers":                       []any{u(c.NGramLayer)}, "ple.ngram_size": u(c.NGramSize),
		"ple.heads_per_ngram": u(c.NGramHeads), "ple.conv_kernel": u(c.NGramKernel), "ple.eos_token_id": u(c.NGramEOS),
		"ple.layer_multipliers": []any{uint64(23703573157769), uint64(20109073645365), uint64(8052911324071)},
		"ple.head_offsets":      offsets, "ple.head_vocab_sizes": sizes,
	} {
		meta["qwen4exp."+key] = v
	}
	return gguf.WriteQuantized(w, &gguf.File{Version: 3, Metadata: meta, Tensors: ts}, formats)
}
