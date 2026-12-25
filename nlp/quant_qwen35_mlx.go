package nlp

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/mlx"
	"github.com/jxsl13/goai/tensor"
)

// QuantQwen35FromMLX builds a dense [QuantQwen35] from an MLX checkpoint of
// a Qwen3.5 model (model_type "qwen3_5" or "qwen3_5_text"), such as
// mlx-community/Qwen3.5-9B-4bit read with [mlx.Open]. Quantized matrices stay
// in MLX's 4-bit format. The vision tower of a multimodal checkpoint is
// ignored.
//
// It renames the tensors to their GGUF names and converts them as llama.cpp
// does, then loads them with [QuantQwen35FromGGUF]: ssm_a becomes -exp(A_log),
// and the value heads of the recurrent layers move from grouped order (the
// value heads of one key head next to each other) to tiled order. Norm gains
// already carry Qwen's +1 offset in MLX checkpoints. Routed (MoE) Qwen3.5
// checkpoints are refused for now.
//
// The model shares no memory with ck except for tensors that need no
// conversion; keep ck's tensors alive while using the model.
func QuantQwen35FromMLX(ck *mlx.Checkpoint) (*QuantQwen35, error) {
	meta, tensors, err := Qwen35GGUFFromMLX(ck)
	if err != nil {
		return nil, err
	}
	return QuantQwen35FromGGUF(meta, tensors)
}

// Qwen35GGUFFromMLX performs the renaming and conversion of
// [QuantQwen35FromMLX] without building the model. It returns the qwen35
// metadata and tensors that a GGUF file of the same model would hold, so they
// can be wrapped in a [gguf.RawFileHandle] for code that loads from GGUF. The
// metadata includes qwen35.context_length from max_position_embeddings when
// the config has it, but no tokenizer keys: add those with
// [BPEGGUFMetadataFromJSON].
func Qwen35GGUFFromMLX(ck *mlx.Checkpoint) (map[string]any, map[string]gguf.QuantTensor, error) {
	if ck == nil {
		return nil, nil, fmt.Errorf("nlp: nil MLX checkpoint")
	}
	cfg := ck.Config
	if tc, ok := cfg["text_config"].(map[string]any); ok {
		cfg = tc
	}
	switch mt, _ := cfg["model_type"].(string); mt {
	case "qwen3_5", "qwen3_5_text":
	default:
		return nil, nil, fmt.Errorf("nlp: MLX model_type %q, want qwen3_5 or qwen3_5_text", mt)
	}
	if n, _ := cfg["num_experts"].(float64); n > 0 {
		return nil, nil, fmt.Errorf("nlp: routed Qwen3.5 MLX checkpoints (%v experts) are not supported", n)
	}
	num := func(key string) (int, error) {
		v, ok := cfg[key].(float64)
		if !ok || v <= 0 || v != math.Trunc(v) || v > math.MaxInt32 {
			return 0, fmt.Errorf("nlp: MLX config %s is %v, want a positive integer", key, cfg[key])
		}
		return int(v), nil
	}
	var g struct{ dim, layers, hidden, heads, kvHeads, headDim, conv, keyHeads, valueHeads, keyDim, valueDim int }
	for _, f := range []struct {
		dst *int
		key string
	}{
		{&g.dim, "hidden_size"}, {&g.layers, "num_hidden_layers"}, {&g.hidden, "intermediate_size"},
		{&g.heads, "num_attention_heads"}, {&g.kvHeads, "num_key_value_heads"}, {&g.headDim, "head_dim"},
		{&g.conv, "linear_conv_kernel_dim"}, {&g.keyHeads, "linear_num_key_heads"}, {&g.valueHeads, "linear_num_value_heads"},
		{&g.keyDim, "linear_key_head_dim"}, {&g.valueDim, "linear_value_head_dim"},
	} {
		v, err := num(f.key)
		if err != nil {
			return nil, nil, err
		}
		*f.dst = v
	}
	if g.keyDim != g.valueDim {
		return nil, nil, fmt.Errorf("nlp: MLX linear_key_head_dim %d differs from linear_value_head_dim %d", g.keyDim, g.valueDim)
	}
	if g.valueHeads%g.keyHeads != 0 {
		return nil, nil, fmt.Errorf("nlp: MLX linear_num_value_heads %d is not a multiple of linear_num_key_heads %d", g.valueHeads, g.keyHeads)
	}
	rope, _ := cfg["rope_parameters"].(map[string]any)
	param := func(key string, def float64) float64 {
		if v, ok := rope[key].(float64); ok {
			return v
		}
		if v, ok := cfg[key].(float64); ok {
			return v
		}
		return def
	}
	ropeDim := int(math.Round(float64(g.headDim) * param("partial_rotary_factor", 1)))
	recurrent := make([]any, g.layers)
	types, _ := cfg["layer_types"].([]any)
	interval, _ := cfg["full_attention_interval"].(float64)
	for l := range recurrent {
		switch {
		case len(types) == g.layers:
			kind, _ := types[l].(string)
			if kind != "linear_attention" && kind != "full_attention" {
				return nil, nil, fmt.Errorf("nlp: MLX layer_types[%d] is %v", l, types[l])
			}
			recurrent[l] = kind == "linear_attention"
		case interval > 0:
			recurrent[l] = (l+1)%int(interval) != 0
		default:
			return nil, nil, fmt.Errorf("nlp: MLX config has neither layer_types for %d layers nor full_attention_interval", g.layers)
		}
	}
	meta := map[string]any{
		ggufArch:                            "qwen35",
		"qwen35." + ggufEmbLen:              uint32(g.dim),
		"qwen35." + ggufBlockCnt:            uint32(g.layers),
		"qwen35." + ggufFFLen:               uint32(g.hidden),
		"qwen35." + ggufHeadCnt:             uint32(g.heads),
		"qwen35." + ggufHeadKV:              uint32(g.kvHeads),
		"qwen35." + ggufKeyLen:              uint32(g.headDim),
		"qwen35." + ggufRopeDim:             uint32(ropeDim),
		"qwen35." + ggufRopeFreq:            float32(param("rope_theta", 10000)),
		"qwen35." + ggufRMSEps:              float32(param("rms_norm_eps", 1e-6)),
		"qwen35." + ggufSSMConvKernel:       uint32(g.conv),
		"qwen35." + ggufSSMGroupCount:       uint32(g.keyHeads),
		"qwen35." + ggufSSMDtRank:           uint32(g.valueHeads),
		"qwen35." + ggufSSMStateSize:        uint32(g.keyDim),
		"qwen35." + ggufSSMInnerSize:        uint32(g.valueHeads * g.valueDim),
		"qwen35." + ggufAttnRecurrentLayers: recurrent,
	}
	if n, ok := cfg["max_position_embeddings"].(float64); ok && n > 0 && n == math.Trunc(n) && n <= math.MaxUint32 {
		meta["qwen35.context_length"] = uint32(n)
	}

	prefix := "model."
	head := "lm_head.weight"
	if _, ok := ck.Tensors["language_model.model.embed_tokens.weight"]; ok {
		prefix, head = "language_model.model.", "language_model.lm_head.weight"
	}
	out := map[string]gguf.QuantTensor{}
	missing := func(name string) error { return fmt.Errorf("nlp: MLX checkpoint lacks %s", name) }
	move := func(dst, src string) error {
		t, ok := ck.Tensors[src]
		if !ok {
			return missing(src)
		}
		out[dst] = t
		return nil
	}
	if err := move("token_embd.weight", prefix+"embed_tokens.weight"); err != nil {
		return nil, nil, err
	}
	if err := move("output_norm.weight", prefix+"norm.weight"); err != nil {
		return nil, nil, err
	}
	if _, ok := ck.Tensors[head]; ok {
		out["output.weight"] = ck.Tensors[head]
	}
	tiled := qwen35TiledHeads(g.keyHeads, g.valueHeads/g.keyHeads)
	for l := range g.layers {
		src, dst := fmt.Sprintf("%slayers.%d.", prefix, l), fmt.Sprintf("blk.%d.", l)
		names := map[string]string{
			"input_layernorm.weight":          "attn_norm.weight",
			"post_attention_layernorm.weight": "post_attention_norm.weight",
			"mlp.gate_proj.weight":            "ffn_gate.weight",
			"mlp.up_proj.weight":              "ffn_up.weight",
			"mlp.down_proj.weight":            "ffn_down.weight",
		}
		if recurrent[l] == false {
			for from, to := range map[string]string{
				"self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
				"self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
				"self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
			} {
				names[from] = to
			}
		} else {
			names["linear_attn.norm.weight"] = "ssm_norm.weight"
		}
		for from, to := range names {
			if err := move(dst+to, src+from); err != nil {
				return nil, nil, err
			}
		}
		if recurrent[l] == false {
			continue
		}
		la := src + "linear_attn."
		vStart := 2 * g.keyHeads * g.keyDim // the value rows follow the query and key rows
		for _, r := range []struct {
			from, to     string
			first, width int
			columns      bool
		}{
			{"in_proj_qkv.weight", "attn_qkv.weight", vStart, g.valueDim, false},
			{"in_proj_z.weight", "attn_gate.weight", 0, g.valueDim, false},
			{"in_proj_a.weight", "ssm_alpha.weight", 0, 1, false},
			{"in_proj_b.weight", "ssm_beta.weight", 0, 1, false},
			{"out_proj.weight", "ssm_out.weight", 0, g.valueDim, true},
			{"conv1d.weight", "ssm_conv1d.weight", vStart, g.valueDim, false},
			{"dt_bias", "ssm_dt.bias", 0, 1, false},
		} {
			t, ok := ck.Tensors[la+r.from]
			if !ok {
				return nil, nil, missing(la + r.from)
			}
			if r.from == "conv1d.weight" { // MLX keeps a trailing unit dimension: [channels, kernel, 1]
				if len(t.Shape) != 3 || t.Shape[2] != 1 {
					return nil, nil, fmt.Errorf("nlp: MLX %s has shape %v, want [channels, kernel, 1]", la+r.from, t.Shape)
				}
				t.Shape = tensor.Shape{t.Shape[0], t.Shape[1]}
			}
			if len(t.Shape) == 1 {
				t.Shape = tensor.Shape{t.Shape[0], 1}
			}
			moved, err := qwen35PermuteHeads(t, tiled, r.first, r.width, r.columns)
			if err != nil {
				return nil, nil, fmt.Errorf("nlp: MLX %s: %w", la+r.from, err)
			}
			if r.from == "dt_bias" {
				moved.Shape = moved.Shape[:1]
			}
			out[dst+r.to] = moved
		}
		a, ok := ck.Tensors[la+"A_log"]
		if !ok {
			return nil, nil, missing(la + "A_log")
		}
		ssmA, err := qwen35NegExp(a, tiled)
		if err != nil {
			return nil, nil, fmt.Errorf("nlp: MLX %s: %w", la+"A_log", err)
		}
		out[dst+"ssm_a"] = ssmA
	}
	for name := range ck.Tensors {
		if strings.HasPrefix(name, prefix+"layers.") && strings.Contains(name, ".mlp.experts.") {
			return nil, nil, fmt.Errorf("nlp: MLX tensor %s belongs to a routed model", name)
		}
	}
	return meta, out, nil
}

// qwen35TiledHeads lists, for each value head in llama.cpp's tiled order
// (head j*keyHeads+k), the value head that holds it in grouped order
// (head k*ratio+j).
func qwen35TiledHeads(keyHeads, ratio int) []int {
	src := make([]int, keyHeads*ratio)
	for g := range src {
		j, k := g/keyHeads, g%keyHeads
		src[g] = k*ratio + j
	}
	return src
}

// qwen35PermuteHeads reorders the value heads of a matrix. Head h covers
// width rows starting at row first, or width columns when columns is set.
func qwen35PermuteHeads(t gguf.QuantTensor, src []int, first, width int, columns bool) (gguf.QuantTensor, error) {
	if len(t.Shape) != 2 || t.Shape[0] <= 0 || t.Shape[1] <= 0 {
		return t, fmt.Errorf("shape %v is not a matrix", t.Shape)
	}
	rows := t.Shape[0]
	if len(t.Data)%rows != 0 {
		return t, fmt.Errorf("%d bytes do not split into %d rows", len(t.Data), rows)
	}
	rowBytes := len(t.Data) / rows
	heads := len(src)
	out := gguf.QuantTensor{Data: make([]byte, len(t.Data)), GGType: t.GGType, Shape: t.Shape}
	copy(out.Data, t.Data)
	if columns {
		if t.Shape[1] != heads*width || rowBytes%heads != 0 {
			return t, fmt.Errorf("%d columns (%d bytes per row) do not split into %d heads of %d", t.Shape[1], rowBytes, heads, width)
		}
		if t.GGType == uint32(gguf.MLX4) && width%64 != 0 {
			return t, fmt.Errorf("value head width %d is not a multiple of the 64-wide quantization groups", width)
		}
		chunk := rowBytes / heads
		for r := range rows {
			row := r * rowBytes
			for h, s := range src {
				copy(out.Data[row+h*chunk:row+(h+1)*chunk], t.Data[row+s*chunk:row+(s+1)*chunk])
			}
		}
		return out, nil
	}
	if first+heads*width != rows {
		return t, fmt.Errorf("%d rows, want %d before %d heads of %d", rows, first, heads, width)
	}
	chunk := width * rowBytes
	base := first * rowBytes
	for h, s := range src {
		copy(out.Data[base+h*chunk:base+(h+1)*chunk], t.Data[base+s*chunk:base+(s+1)*chunk])
	}
	return out, nil
}

// qwen35NegExp turns A_log into llama.cpp's ssm_a = -exp(A_log), in tiled
// head order, as float32.
func qwen35NegExp(t gguf.QuantTensor, src []int) (gguf.QuantTensor, error) {
	v, err := t.Dequantize()
	if err != nil {
		return t, err
	}
	logs := v.Contiguous().Storage().F32()
	if len(logs) != len(src) {
		return t, fmt.Errorf("%d values for %d value heads", len(logs), len(src))
	}
	data := make([]byte, 4*len(src))
	for h, s := range src {
		binary.LittleEndian.PutUint32(data[4*h:], math.Float32bits(float32(-math.Exp(float64(logs[s])))))
	}
	return gguf.QuantTensor{Data: data, GGType: uint32(gguf.F32), Shape: tensor.Shape{len(src)}}, nil
}
