package testutil

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// SparkFixture creates two Spark layers with different head counts and rotary profiles.
func SparkFixture(t testing.TB, width int) (map[string]any, map[string]*tensor.Tensor) {
	t.Helper()
	const dim, vocab, hidden = 64, 32, 96
	meta := map[string]any{
		"general.architecture": "spark2_5", "spark2_5.context_length": uint32(64),
		"spark2_5.embedding_length": uint32(dim), "spark2_5.block_count": uint32(2),
		"spark2_5.feed_forward_length": uint32(hidden), "spark2_5.attention.head_count": []any{uint32(2), uint32(1)},
		"spark2_5.attention.head_count_kv": uint32(1), "spark2_5.attention.key_length": uint32(width),
		"spark2_5.attention.value_length": uint32(width), "spark2_5.attention.sliding_window": uint32(4),
		"spark2_5.attention.sliding_window_pattern": []any{true, false},
		"spark2_5.attention.layer_norm_rms_epsilon": float32(1e-5), "spark2_5.rope.dimension_count": uint32(width / 4),
		"spark2_5.rope.dimension_count_swa": uint32(width), "spark2_5.rope.freq_base_swa": float32(5000),
	}
	weights := map[string]*tensor.Tensor{}
	seed := 0
	add := func(name string, mean, scale float32, shape ...int) {
		t.Helper()
		x := tensor.New(tensor.F32, tensor.Shape(shape))
		seed++
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = mean + scale*float32((i*73+seed*19+i/127)%173-86)/86
		}
		weights[name] = x
	}
	add("token_embd.weight", 0, 0.25, vocab, dim)
	add("output_norm.weight", 1, 0.125, dim)
	for i, heads := range []int{2, 1} {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_qkv.weight", 0, 0.125, (heads+2)*width, dim)
		add(p+"attn_output.weight", 0, 0.0625, dim, heads*width)
		add(p+"attn_gate.weight", 0, 0.125, heads, dim)
		add(p+"attn_norm.weight", 1, 0.125, dim)
		add(p+"ffn_norm.weight", 1, 0.125, dim)
		add(p+"ffn_gate.weight", 0, 0.0625, hidden, dim)
		add(p+"ffn_up.weight", 0, 0.0625, hidden, dim)
		add(p+"ffn_down.weight", 0, 0.0625, dim, hidden)
	}
	return meta, weights
}
