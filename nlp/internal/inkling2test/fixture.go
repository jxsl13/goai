// Package inkling2test provides shared CPU and GPU decoder fixtures.
package inkling2test

import (
	"strconv"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/internal/inkling2"
	"github.com/jxsl13/goai/tensor"
)

// MiniMetadata reproduces the pinned checkpoint's physical layer geometry.
func MiniMetadata() map[string]any {
	meta := map[string]any{"general.architecture": inkling2.Architecture}
	const prefix = inkling2.Architecture + "."
	for key, value := range map[string]uint32{
		"context_length": 1048576, "embedding_length": 2304, "block_count": 24,
		"vocab_size": 201024, "vocab_size_unpadded": 200058, "expert_count": 128,
		"loop.start": 6, "loop.end": 18, "loop.count": 3, "loop.gate_rank": 64,
		"attn_res.block_size": 6, "shortconv.l_cache": 4, "attention.sliding_window": 1024,
		"attention.relative_length": 16, "attention.relative_extent": 1024, "attention.log_scale_floor": 8192,
		"expert_feed_forward_length": 1152, "expert_used_count": 8,
		"attention.key_length": 128, "attention.key_length_swa": 128,
		"attention.value_length": 128, "attention.value_length_swa": 128,
	} {
		meta[prefix+key] = value
	}
	for key, value := range map[string]float32{
		"attention.layer_norm_rms_epsilon": 1e-6, "attention.qk_clip": 22.627417,
		"attention.relative_clip": 8, "attention.log_scale_alpha": 0.1,
		"activation.situ_beta": 4, "activation.situ_linear_beta": 25,
		"expert_weights_scale": 8, "final_logit_softcapping": 30,
	} {
		meta[prefix+key] = value
	}
	heads, kvHeads, sliding := make([]any, 24), make([]any, 24), make([]any, 24)
	for i := range heads {
		heads[i], kvHeads[i], sliding[i] = uint32(24), uint32(8), i%6 != 5
	}
	meta[prefix+"attention.head_count"] = heads
	meta[prefix+"attention.head_count_kv"] = kvHeads
	meta[prefix+"attention.sliding_window_pattern"] = sliding
	return meta
}

// Fixture builds a compact four-layer graph with the real attention head geometry.
func Fixture(t testing.TB, packed bool) *gguf.RawFileHandle {
	t.Helper()
	const vocab, padded, layers, experts, relative, taps, rank = 24, 28, 4, 3, 4, 3, 2
	dim, hidden := 8, 5
	if packed {
		dim, hidden = 64, 64
	}
	const heads, kvHeads, headDim = 24, 8, 128
	const qWidth, kvWidth = heads * headDim, kvHeads * headDim
	meta := MiniMetadata()
	const prefix = inkling2.Architecture + "."
	for key, value := range map[string]uint32{
		"context_length": 16, "embedding_length": uint32(dim), "block_count": layers,
		"vocab_size": padded, "vocab_size_unpadded": vocab, "expert_count": experts,
		"loop.start": 1, "loop.end": 3, "loop.count": 3, "loop.gate_rank": rank,
		"attn_res.block_size": 1, "shortconv.l_cache": taps, "attention.sliding_window": 3,
		"attention.relative_length": relative, "attention.relative_extent": 4, "attention.log_scale_floor": 3,
		"expert_feed_forward_length": uint32(hidden), "expert_used_count": 2,
		"attention.head_count": heads, "attention.head_count_kv": kvHeads,
	} {
		meta[prefix+key] = value
	}
	meta[prefix+"attention.sliding_window_pattern"] = []any{true, false, true, false}
	weights := make(map[string]gguf.QuantTensor)
	seed := uint32(19)
	put := func(name string, shape ...int) {
		t.Helper()
		if packed && len(shape) == 3 {
			values := make([]byte, tensor.Shape(shape).Numel()/64*36)
			for i := range values {
				seed = 1664525*seed + 1013904223
				if i%36 < 4 {
					values[i] = byte(15 + seed%14)
				} else {
					values[i] = byte(seed >> 24)
				}
			}
			weights[name] = gguf.QuantTensor{Data: values, GGType: uint32(gguf.NVFP4), Shape: tensor.Shape(shape)}
			return
		}
		values := tensor.New(tensor.F32, tensor.Shape(shape))
		for i := range values.Storage().F32() {
			seed = 1664525*seed + 1013904223
			v := float32(int32(seed>>16)-32768) / 131072
			if len(shape) == 1 {
				v += 0.9
			}
			values.Storage().F32()[i] = v
		}
		data, err := gguf.Quantize(values, gguf.F32)
		if err != nil {
			t.Fatal(err)
		}
		weights[name] = gguf.QuantTensor{Data: data, GGType: uint32(gguf.F32), Shape: tensor.Shape(shape)}
	}
	put("token_embd.weight", padded, dim)
	put("output.weight", padded, dim)
	for _, key := range []string{"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"} {
		put(key, dim)
	}
	for layer := range layers {
		p := "blk." + strconv.Itoa(layer) + "."
		put(p+"attn_q.weight", qWidth, dim)
		put(p+"attn_gate.weight", qWidth, dim)
		put(p+"attn_k.weight", kvWidth, dim)
		put(p+"attn_v.weight", kvWidth, dim)
		put(p+"attn_output.weight", dim, qWidth)
		put(p+"attn_sink_proj.weight", heads, dim)
		put(p+"attn_rel.weight", heads*relative, dim)
		put(p+"attn_q_clip.weight", heads, headDim)
		put(p+"attn_rel_clip.weight", heads, relative)
		put(p+"attn_k_conv.weight", kvWidth, taps)
		put(p+"attn_v_conv.weight", kvWidth, taps)
		put(p+"attn_post_conv.weight", dim, taps)
		put(p+"ffn_post_conv.weight", dim, taps)
		put(p+"ffn_res_query.weight", dim)
		put(p+"ffn_norm.weight", dim)
		put(p+"ffn_gate_inp.weight", experts, dim)
		put(p+"ffn_gate_up_exps.weight", experts, 2*hidden, dim)
		put(p+"ffn_down_exps.weight", experts, dim, hidden)
		put(p+"exp_probs_b.bias", experts)
		put(p+"ffn_gate_up_exps.scale", experts)
		put(p+"ffn_down_exps.scale", experts)
		if layer%2 == 0 {
			put(p+"attn_norm.weight", dim)
			put(p+"attn_rel_bias.weight", 3, relative)
			if layer > 0 {
				put(p+"attn_res_query.weight", dim)
			}
		} else {
			for _, channel := range []string{"q", "k", "v"} {
				put(p+"attn_"+channel+"_inp_norm.weight", dim)
			}
			put(p+"attn_rel_bias.weight", 4, relative)
			put(p+"attn_res_query.weight", 3, dim)
			put(p+"attn_k_conv_proj.weight", kvHeads*taps, dim)
			put(p+"attn_v_conv_proj.weight", kvHeads*taps, dim)
		}
		if layer == 1 || layer == 2 {
			put(p+"loop_msg_query.weight", 4, dim)
			for _, channel := range []string{"q", "k", "v", "ffn"} {
				name := p + "loop_" + channel + "_ctrl_"
				put(name+"down.weight", rank, 2*dim)
				put(name+"gain.weight", dim, rank)
				put(name+"forget.weight", dim, rank)
			}
		}
	}
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Version: 3, Metadata: meta, Tensors: weights}}
}
