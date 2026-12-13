package testutil

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Qwen35Fixture is the geometry of the synthetic checkpoint written by
// [WriteQwen35GGUF]: three Gated DeltaNet layers followed by one gated
// attention layer, with 128-wide delta heads as in real Qwen3.5 models.
var Qwen35Fixture = struct {
	Vocab, Dim, Layers, Hidden, Heads, KVHeads, HeadDim, RopeDim int
	ConvKernel, KeyHeads, ValueHeads, StateDim, Context          int
}{
	Vocab: 64, Dim: 64, Layers: 4, Hidden: 96, Heads: 2, KVHeads: 1, HeadDim: 256, RopeDim: 64,
	ConvKernel: 4, KeyHeads: 1, ValueHeads: 2, StateDim: 128, Context: 64,
}

// WriteQwen35GGUF writes the checkpoint of [EncodeQwen35GGUF] to a
// temporary file and returns its path.
func WriteQwen35GGUF(t testing.TB) string {
	t.Helper()
	return writeQwen35GGUF(t, EncodeQwen35GGUF)
}

// WriteQwen38GGUF uses the 27B checkpoint's three value heads per key head and
// the same 128-wide recurrent and 256-wide attention heads. Both layouts encode
// the same weights so tests can compare split and packed projections.
func WriteQwen38GGUF(t testing.TB, packed bool) string {
	t.Helper()
	return writeQwen35GGUF(t, func(w io.Writer) error {
		return encodeQwen35GGUF(w, 2, 6, packed, false)
	})
}

// WriteQwen35MoEGGUF writes a routed fixture with Q4_K gate/up banks, Q5_K
// down banks, a shared expert, and a declared trailing MTP block.
func WriteQwen35MoEGGUF(t testing.TB) string {
	t.Helper()
	return writeQwen35GGUF(t, func(w io.Writer) error {
		return encodeQwen35GGUF(w, 2, 4, false, true)
	})
}

func writeQwen35GGUF(t testing.TB, encode func(io.Writer) error) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "qwen35.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := encode(f)
	if err := f.Close(); writeErr != nil || err != nil {
		t.Fatalf("write qwen35 GGUF: %v, close: %v", writeErr, err)
	}
	return path
}

// EncodeQwen35GGUF writes a deterministic Q8_0 checkpoint with
// general.architecture "qwen35" and the [Qwen35Fixture] geometry to w.
// Every tensor has a distinct non-trivial value pattern, so swapped or
// misread tensors change the logits.
func EncodeQwen35GGUF(w io.Writer) error {
	return encodeQwen35GGUF(w, Qwen35Fixture.KeyHeads, Qwen35Fixture.ValueHeads, false, false)
}

func encodeQwen35GGUF(w io.Writer, keyHeads, valueHeads int, packed, moe bool) error {
	c := Qwen35Fixture
	c.KeyHeads, c.ValueHeads = keyHeads, valueHeads
	const experts, topK = 16, 8
	if moe {
		c.Dim, c.Hidden = 256, 512
	}
	keyDim, valueDim := c.KeyHeads*c.StateDim, c.ValueHeads*c.StateDim
	convDim := 2*keyDim + valueDim
	seed := 0.0
	fill := func(scale, offset float64, shape ...int) *tensor.Tensor {
		seed += 1.37
		n := 1
		for _, s := range shape {
			n *= s
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(offset + scale*math.Sin(seed+0.91*float64(i)+0.013*float64(i*i%97)))
		}
		return tensor.FromFloat32(tensor.Shape(shape), data)
	}
	ts := map[string]*tensor.Tensor{
		"token_embd.weight":  fill(0.5, 0, c.Vocab, c.Dim),
		"output_norm.weight": fill(0.2, 1, c.Dim),
		"output.weight":      fill(0.3, 0, c.Vocab, c.Dim),
	}
	pack := func(name, first, second string) {
		a, b := ts[first], ts[second]
		data := slices.Concat(a.Storage().F32(), b.Storage().F32())
		ts[name] = tensor.FromFloat32(tensor.Shape{a.Shape()[0] + b.Shape()[0], c.Dim}, data)
		delete(ts, first)
		delete(ts, second)
	}
	for l := range c.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		ts[p+"attn_norm.weight"] = fill(0.2, 1, c.Dim)
		ts[p+"post_attention_norm.weight"] = fill(0.2, 1, c.Dim)
		if moe {
			ts[p+"ffn_gate_exps.weight"] = fill(0.025, 0, experts, c.Hidden, c.Dim)
			ts[p+"ffn_up_exps.weight"] = fill(0.025, 0, experts, c.Hidden, c.Dim)
			ts[p+"ffn_down_exps.weight"] = fill(0.025, 0, experts, c.Dim, c.Hidden)
			ts[p+"ffn_gate_inp.weight"] = fill(0.17, 0, experts, c.Dim)
			ts[p+"ffn_gate_shexp.weight"] = fill(0.03, 0, c.Hidden, c.Dim)
			ts[p+"ffn_up_shexp.weight"] = fill(0.03, 0, c.Hidden, c.Dim)
			ts[p+"ffn_down_shexp.weight"] = fill(0.03, 0, c.Dim, c.Hidden)
			ts[p+"ffn_gate_inp_shexp.weight"] = fill(0.12, 0, c.Dim)
		} else {
			ts[p+"ffn_gate.weight"] = fill(0.2, 0, c.Hidden, c.Dim)
			ts[p+"ffn_up.weight"] = fill(0.2, 0, c.Hidden, c.Dim)
			ts[p+"ffn_down.weight"] = fill(0.2, 0, c.Dim, c.Hidden)
		}
		if (l+1)%4 == 0 {
			ts[p+"attn_q.weight"] = fill(0.25, 0, 2*c.Heads*c.HeadDim, c.Dim)
			ts[p+"attn_k.weight"] = fill(0.25, 0, c.KVHeads*c.HeadDim, c.Dim)
			ts[p+"attn_v.weight"] = fill(0.25, 0, c.KVHeads*c.HeadDim, c.Dim)
			ts[p+"attn_output.weight"] = fill(0.2, 0, c.Dim, c.Heads*c.HeadDim)
			ts[p+"attn_q_norm.weight"] = fill(0.2, 1, c.HeadDim)
			ts[p+"attn_k_norm.weight"] = fill(0.2, 1, c.HeadDim)
			continue
		}
		ts[p+"attn_qkv.weight"] = fill(0.25, 0, convDim, c.Dim)
		ts[p+"attn_gate.weight"] = fill(0.25, 0, valueDim, c.Dim)
		ts[p+"ssm_beta.weight"] = fill(0.3, 0, c.ValueHeads, c.Dim)
		ts[p+"ssm_alpha.weight"] = fill(0.3, 0, c.ValueHeads, c.Dim)
		if packed {
			pack(p+"attn_qkv_gate.weight", p+"attn_qkv.weight", p+"attn_gate.weight")
			pack(p+"ssm_beta_alpha.weight", p+"ssm_beta.weight", p+"ssm_alpha.weight")
		}
		ts[p+"ssm_out.weight"] = fill(0.15, 0, c.Dim, valueDim)
		ts[p+"ssm_conv1d.weight"] = fill(0.4, 0, convDim, c.ConvKernel)
		ts[p+"ssm_dt.bias"] = fill(0.5, 0.2, c.ValueHeads)
		ts[p+"ssm_a"] = fill(0.4, -0.8, c.ValueHeads)
		ts[p+"ssm_norm.weight"] = fill(0.2, 1, c.StateDim)
	}
	formats := make(map[string]gguf.QuantType)
	for name, v := range ts {
		// llama.cpp keeps the conv kernel in f32.
		switch {
		case moe && (strings.HasSuffix(name, "ssm_beta.weight") || strings.HasSuffix(name, "ssm_alpha.weight")):
			// The routed checkpoint stores these small projections in float32.
		case strings.HasSuffix(name, "ffn_down_exps.weight"):
			formats[name] = gguf.Q5_K
		case strings.HasSuffix(name, "_exps.weight"):
			formats[name] = gguf.Q4_K
		case v.Ndim() == 2 && !strings.HasSuffix(name, "ssm_conv1d.weight") && !strings.HasSuffix(name, "ffn_gate_inp.weight"):
			formats[name] = gguf.Q8_0
		}
	}
	u := func(v int) uint32 { return uint32(v) }
	meta := map[string]any{
		"general.architecture":                    "qwen35",
		"qwen35.block_count":                      u(c.Layers),
		"qwen35.context_length":                   u(c.Context),
		"qwen35.embedding_length":                 u(c.Dim),
		"qwen35.feed_forward_length":              u(c.Hidden),
		"qwen35.attention.head_count":             u(c.Heads),
		"qwen35.attention.head_count_kv":          u(c.KVHeads),
		"qwen35.attention.key_length":             u(c.HeadDim),
		"qwen35.attention.value_length":           u(c.HeadDim),
		"qwen35.attention.layer_norm_rms_epsilon": float32(1e-6),
		"qwen35.rope.dimension_count":             u(c.RopeDim),
		"qwen35.rope.freq_base":                   float32(10000),
		"qwen35.ssm.conv_kernel":                  u(c.ConvKernel),
		"qwen35.ssm.state_size":                   u(c.StateDim),
		"qwen35.ssm.group_count":                  u(c.KeyHeads),
		"qwen35.ssm.time_step_rank":               u(c.ValueHeads),
		"qwen35.ssm.inner_size":                   u(valueDim),
		"qwen35.full_attention_interval":          u(4),
	}
	if moe {
		routed := map[string]any{"general.architecture": "qwen35moe"}
		for name, value := range meta {
			if suffix, ok := strings.CutPrefix(name, "qwen35."); ok {
				routed["qwen35moe."+suffix] = value
			}
		}
		delete(routed, "qwen35moe.feed_forward_length")
		routed["qwen35moe.expert_feed_forward_length"] = u(c.Hidden)
		routed["qwen35moe.expert_shared_feed_forward_length"] = u(c.Hidden)
		routed["qwen35moe.expert_count"] = u(experts)
		routed["qwen35moe.expert_used_count"] = u(topK)
		routed["qwen35moe.block_count"] = u(c.Layers + 1)
		routed["qwen35moe.nextn_predict_layers"] = u(1)
		meta = routed
	}
	return gguf.WriteQuantized(w, &gguf.File{Version: 3, Metadata: meta, Tensors: ts}, formats)
}

// AppendQwen35Draft attaches a single full-attention MTP fixture to a raw model.
func AppendQwen35Draft(raw *gguf.RawFile, blocks, dim int) error {
	arch := raw.Metadata["general.architecture"].(string)
	raw.Metadata[arch+".block_count"] = uint32(blocks + 1)
	raw.Metadata[arch+".nextn_predict_layers"] = uint32(1)
	last := fmt.Sprintf("blk.%d.", blocks-1)
	draft := fmt.Sprintf("blk.%d.", blocks)
	for name, qt := range raw.Tensors {
		if suffix, ok := strings.CutPrefix(name, last); ok {
			raw.Tensors[draft+suffix] = qt
		}
	}
	// The trailing block uses full attention even where the trunk pattern
	// would put a recurrent mixer. Give its merge weight the on-disk rank and
	// shape. Zero weights make the greedy draft select token zero.
	shape := tensor.Shape{dim, 2 * dim}
	merge, err := gguf.Quantize(tensor.Zeros(tensor.F32, shape), gguf.Q8_0)
	if err != nil {
		return err
	}
	raw.Tensors[draft+"nextn.eh_proj.weight"] = gguf.QuantTensor{Data: merge, Shape: shape, GGType: uint32(gguf.Q8_0)}
	raw.Tensors[draft+"nextn.enorm.weight"] = raw.Tensors[last+"attn_norm.weight"]
	raw.Tensors[draft+"nextn.hnorm.weight"] = raw.Tensors[last+"post_attention_norm.weight"]
	return nil
}
