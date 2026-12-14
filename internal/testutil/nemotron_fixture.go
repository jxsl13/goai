package testutil

import (
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// NemotronHFixture constructs recurrent, NoPE attention, and sparse expert layers.
func NemotronHFixture(t testing.TB) *gguf.RawFileHandle {
	t.Helper()
	const dim, vocab, heads, stateWidth, groups, taps = 32, 32, 4, 128, 2, 3
	const p = "nemotron_h_moe."
	meta := map[string]any{
		"general.architecture": "nemotron_h_moe",
		p + "embedding_length": uint32(dim), p + "block_count": uint32(3), p + "context_length": uint32(64),
		p + "attention.head_count": uint32(2), p + "attention.head_count_kv": []any{uint32(0), uint32(1), uint32(0)},
		p + "attention.key_length": uint32(64), p + "attention.value_length": uint32(64),
		p + "attention.layer_norm_epsilon": float32(1e-5), p + "feed_forward_length": []any{uint32(0), uint32(0), uint32(32)},
		p + "ssm.conv_kernel": uint32(taps), p + "ssm.inner_size": uint32(dim), p + "ssm.state_size": uint32(stateWidth),
		p + "ssm.time_step_rank": uint32(heads), p + "ssm.group_count": uint32(groups),
		p + "expert_count": uint32(3), p + "expert_feed_forward_length": uint32(32), p + "expert_used_count": uint32(2),
		p + "expert_shared_feed_forward_length": uint32(64), p + "expert_weights_scale": float32(2.5), p + "expert_weights_norm": true,
	}
	weights := make(map[string]gguf.QuantTensor)
	add := func(name string, qt gguf.QuantType, mean, scale float32, shape ...int) {
		t.Helper()
		x := tensor.New(tensor.F32, tensor.Shape(shape))
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = mean + scale*float32((i*73+len(name)*19+i/127)%173-86)/86
		}
		raw, err := gguf.Quantize(x, qt)
		if err != nil {
			t.Fatal(err)
		}
		weights[name] = gguf.QuantTensor{Data: raw, Shape: x.Shape(), GGType: uint32(qt)}
	}
	add("token_embd.weight", gguf.Q8_0, 0, 0.25, vocab, dim)
	add("output_norm.weight", gguf.F32, 1, 0.1, dim)
	for _, name := range []string{"blk.0.", "blk.1.", "blk.2."} {
		add(name+"attn_norm.weight", gguf.F32, 1, 0.1, dim)
	}
	const conv = dim + 2*groups*stateWidth
	add("blk.0.ssm_in.weight", gguf.Q8_0, 0, 0.1, dim+conv+heads, dim)
	add("blk.0.ssm_out.weight", gguf.Q8_0, 0, 0.1, dim, dim)
	add("blk.0.ssm_conv1d.weight", gguf.F32, 0, 0.2, conv, taps)
	add("blk.0.ssm_conv1d.bias", gguf.F32, 0, 0.1, conv)
	add("blk.0.ssm_dt.bias", gguf.F32, 0, 0.1, heads)
	add("blk.0.ssm_a", gguf.F32, -1, 0.1, heads, 1)
	add("blk.0.ssm_d", gguf.F32, 1, 0.1, heads, 1)
	add("blk.0.ssm_norm.weight", gguf.F32, 1, 0.1, groups, dim/groups)
	add("blk.1.attn_qkv.weight", gguf.Q8_0, 0, 0.1, 256, dim)
	add("blk.1.attn_output.weight", gguf.Q8_0, 0, 0.1, dim, 128)
	add("blk.2.ffn_gate_inp.weight", gguf.F32, 0, 0.1, 3, dim)
	add("blk.2.exp_probs_b.bias", gguf.F32, 0, 0.2, 3)
	add("blk.2.ffn_up_exps.weight", gguf.Q4_0, 0, 0.1, 3, 32, dim)
	add("blk.2.ffn_down_exps.weight", gguf.Q4_0, 0, 0.1, 3, dim, 32)
	add("blk.2.ffn_up_shexp.weight", gguf.Q8_0, 0, 0.1, 64, dim)
	add("blk.2.ffn_down_shexp.weight", gguf.Q8_0, 0, 0.1, dim, 64)
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: meta, Tensors: weights}}
}
