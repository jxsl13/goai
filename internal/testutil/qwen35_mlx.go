package testutil

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// stTensor is one tensor of a safetensors file written by writeSafetensors.
type stTensor struct {
	dtype string
	shape []int
	data  []byte
}

func writeSafetensors(t testing.TB, path string, ts map[string]stTensor) {
	t.Helper()
	names := make([]string, 0, len(ts))
	for n := range ts {
		names = append(names, n)
	}
	sort.Strings(names)
	hdr := map[string]any{}
	var body []byte
	for _, n := range names {
		e := ts[n]
		hdr[n] = map[string]any{"dtype": e.dtype, "shape": e.shape, "data_offsets": []int{len(body), len(body) + len(e.data)}}
		body = append(body, e.data...)
	}
	h, err := json.Marshal(hdr)
	if err != nil {
		t.Fatal(err)
	}
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(h)))
	if err := os.WriteFile(path, append(append(out, h...), body...), 0o644); err != nil {
		t.Fatal(err)
	}
}

// WriteQwen35MLX re-encodes the Qwen3.8 GGUF fixture (two key heads, three
// value heads each) the way the MLX loader expects it to arrive: matrices whose
// width is a multiple of 64 in MLX4, the others in BF16, small tensors in F32.
// It returns the GGUF-named reference tensors and the directory of an MLX
// checkpoint holding the same values under MLX names and in MLX layout.
func WriteQwen35MLX(t testing.TB) (map[string]any, map[string]gguf.QuantTensor, string) {
	t.Helper()
	return writeQwen35MLX(t, false)
}

// WriteQwen35MoEMLX does the same for the routed fixture of
// [WriteQwen35MoEGGUF] (two key heads, two value heads each, 16 experts):
// the expert banks become [experts, out, in] MLX4 stacks under
// mlp.switch_mlp, and the router and the shared expert's gate are quantized
// with 8 bits, as in mlx-community's Qwen3.6-35B-A3B-4bit, so the reference
// holds their 8-bit values as F32. The trailing MTP block is left out.
func WriteQwen35MoEMLX(t testing.TB) (map[string]any, map[string]gguf.QuantTensor, string) {
	t.Helper()
	return writeQwen35MLX(t, true)
}

// eightBit quantizes v in affine 8-bit groups of 64 as MLX does and returns
// the codes, the BF16 scales and biases, and the decoded values as F32 bytes.
func eightBit(v []float32) (codes, scales, biases, decoded []byte) {
	bf := func(x float32) uint16 { return uint16(math.Float32bits(x) >> 16) }
	for g := 0; g < len(v); g += 64 {
		group := v[g : g+64]
		lo, hi := group[0], group[0]
		for _, x := range group {
			lo, hi = min(lo, x), max(hi, x)
		}
		sb, bb := bf(max(hi-lo, 1e-6)/255), bf(lo)
		scales, biases = binary.LittleEndian.AppendUint16(scales, sb), binary.LittleEndian.AppendUint16(biases, bb)
		scale, bias := math.Float32frombits(uint32(sb)<<16), math.Float32frombits(uint32(bb)<<16)
		for _, x := range group {
			q := byte(min(255, max(0, math.Round(float64((x-bias)/scale)))))
			codes = append(codes, q)
			decoded = binary.LittleEndian.AppendUint32(decoded, math.Float32bits(scale*float32(q)+bias))
		}
	}
	return codes, scales, biases, decoded
}

func writeQwen35MLX(t testing.TB, moe bool) (map[string]any, map[string]gguf.QuantTensor, string) {
	t.Helper()
	path, ratio := WriteQwen38GGUF(t, false), 3
	if moe {
		path, ratio = WriteQwen35MoEGGUF(t), 2
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	const keyHeads, headDim = 2, 128
	eight := func(name string) bool {
		return strings.HasSuffix(name, "ffn_gate_inp.weight") || strings.HasSuffix(name, "ffn_gate_inp_shexp.weight")
	}

	ref := map[string]gguf.QuantTensor{}
	eightBits := map[string][3][]byte{}
	for name, qt := range raw.Tensors {
		if strings.HasPrefix(name, "blk.4.") { // the MTP block
			continue
		}
		v, err := qt.Dequantize()
		if err != nil {
			t.Fatal(err)
		}
		v = v.Contiguous()
		if moe && eight(name) {
			codes, scales, biases, decoded := eightBit(v.Storage().F32())
			eightBits[name] = [3][]byte{codes, scales, biases}
			ref[name] = gguf.QuantTensor{Data: decoded, GGType: uint32(gguf.F32), Shape: qt.Shape}
			continue
		}
		enc := gguf.F32
		if len(qt.Shape) >= 2 && !strings.HasSuffix(name, "ssm_conv1d.weight") {
			enc = gguf.BF16
			if qt.Shape[len(qt.Shape)-1]%64 == 0 {
				enc = gguf.MLX4
			}
		}
		data, err := gguf.Quantize(v, enc)
		if err != nil {
			t.Fatal(err)
		}
		ref[name] = gguf.QuantTensor{Data: data, GGType: uint32(enc), Shape: qt.Shape}
	}

	// MLX value head k*ratio+j holds GGUF value head j*keyHeads+k.
	grouped := func(qt gguf.QuantTensor, first, width int, columns bool) []byte {
		rows := qt.Shape[0]
		rowBytes := len(qt.Data) / rows
		out := append([]byte(nil), qt.Data...)
		for j := range ratio {
			for k := range keyHeads {
				g, m := j*keyHeads+k, k*ratio+j
				if columns {
					chunk := rowBytes / (keyHeads * ratio)
					for r := range rows {
						copy(out[r*rowBytes+m*chunk:][:chunk], qt.Data[r*rowBytes+g*chunk:][:chunk])
					}
					continue
				}
				chunk := width * rowBytes
				copy(out[first*rowBytes+m*chunk:][:chunk], qt.Data[first*rowBytes+g*chunk:][:chunk])
			}
		}
		return out
	}
	files := map[string]stTensor{}
	put := func(name string, qt gguf.QuantTensor, data []byte, shape ...int) {
		if shape == nil {
			shape = qt.Shape
		}
		if qt.GGType != uint32(gguf.MLX4) {
			files[name] = stTensor{map[gguf.QuantType]string{gguf.F32: "F32", gguf.BF16: "BF16"}[gguf.QuantType(qt.GGType)], shape, data}
			return
		}
		base := strings.TrimSuffix(name, ".weight")
		lead, groups := shape[:len(shape)-1], shape[len(shape)-1]/64
		rows := 1
		for _, d := range lead {
			rows *= d
		}
		var codes, scales, biases []byte
		for g := range rows * groups {
			blk := data[g*36 : (g+1)*36]
			scales, biases, codes = append(scales, blk[0:2]...), append(biases, blk[2:4]...), append(codes, blk[4:]...)
		}
		with := func(last int) []int { return append(append([]int(nil), lead...), last) }
		files[name] = stTensor{"U32", with(groups * 8), codes}
		files[base+".scales"] = stTensor{"BF16", with(groups), scales}
		files[base+".biases"] = stTensor{"BF16", with(groups), biases}
	}
	putEight := func(name, gg string, shape ...int) {
		e, base := eightBits[gg], strings.TrimSuffix(name, ".weight")
		groups := shape[1] / 64
		files[name] = stTensor{"U32", []int{shape[0], 16 * groups}, e[0]}
		files[base+".scales"] = stTensor{"BF16", []int{shape[0], groups}, e[1]}
		files[base+".biases"] = stTensor{"BF16", []int{shape[0], groups}, e[2]}
	}
	quantization := map[string]any{"group_size": 64, "bits": 4, "mode": "affine"}
	const p = "language_model.model."
	put(p+"embed_tokens.weight", ref["token_embd.weight"], ref["token_embd.weight"].Data)
	put(p+"norm.weight", ref["output_norm.weight"], ref["output_norm.weight"].Data)
	put("language_model.lm_head.weight", ref["output.weight"], ref["output.weight"].Data)
	vStart := 2 * keyHeads * headDim
	for l := range 4 {
		g, m := fmt.Sprintf("blk.%d.", l), fmt.Sprintf("%slayers.%d.", p, l)
		plain := map[string]string{
			"attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
			"ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight", "ffn_down.weight": "mlp.down_proj.weight",
		}
		if moe {
			plain = map[string]string{
				"attn_norm.weight": "input_layernorm.weight", "post_attention_norm.weight": "post_attention_layernorm.weight",
				"ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight", "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
				"ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight", "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
				"ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight", "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
			}
			router := ref[g+"ffn_gate_inp.weight"]
			putEight(m+"mlp.gate.weight", g+"ffn_gate_inp.weight", router.Shape...)
			putEight(m+"mlp.shared_expert_gate.weight", g+"ffn_gate_inp_shexp.weight", 1, router.Shape[1])
			for _, module := range []string{"mlp.gate", "mlp.shared_expert_gate"} {
				quantization[m+module] = map[string]any{"group_size": 64, "bits": 8}
			}
		}
		if l == 3 {
			for from, to := range map[string]string{
				"attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight",
				"attn_v.weight": "self_attn.v_proj.weight", "attn_output.weight": "self_attn.o_proj.weight",
				"attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
			} {
				plain[from] = to
			}
		} else {
			plain["ssm_norm.weight"] = "linear_attn.norm.weight"
			la := m + "linear_attn."
			qkv, gate, out := ref[g+"attn_qkv.weight"], ref[g+"attn_gate.weight"], ref[g+"ssm_out.weight"]
			put(la+"in_proj_qkv.weight", qkv, grouped(qkv, vStart, headDim, false))
			put(la+"in_proj_z.weight", gate, grouped(gate, 0, headDim, false))
			put(la+"out_proj.weight", out, grouped(out, 0, headDim, true))
			for from, to := range map[string]string{"ssm_alpha.weight": "in_proj_a.weight", "ssm_beta.weight": "in_proj_b.weight"} {
				put(la+to, ref[g+from], grouped(ref[g+from], 0, 1, false))
			}
			conv := ref[g+"ssm_conv1d.weight"]
			put(la+"conv1d.weight", conv, grouped(conv, vStart, headDim, false), conv.Shape[0], conv.Shape[1], 1)
			dt := ref[g+"ssm_dt.bias"]
			dt.Shape = tensor.Shape{dt.Shape[0], 1}
			put(la+"dt_bias", dt, grouped(dt, 0, 1, false), dt.Shape[0])
			a := ref[g+"ssm_a"]
			logs := make([]byte, len(a.Data))
			for i := range a.Data[:len(a.Data)/4] {
				v := math.Float32frombits(binary.LittleEndian.Uint32(a.Data[4*i:]))
				binary.LittleEndian.PutUint32(logs[4*i:], math.Float32bits(float32(math.Log(-float64(v)))))
			}
			a.Data, a.Shape = logs, tensor.Shape{len(logs) / 4, 1}
			put(la+"A_log", a, grouped(a, 0, 1, false), a.Shape[0])
		}
		for from, to := range plain {
			put(m+to, ref[g+from], ref[g+from].Data)
		}
	}
	dir := t.TempDir()
	writeSafetensors(t, filepath.Join(dir, "model.safetensors"), files)
	f := Qwen35Fixture
	text := map[string]any{"model_type": "qwen3_5_text", "hidden_size": f.Dim, "intermediate_size": f.Hidden}
	modelType := "qwen3_5"
	if moe {
		modelType = "qwen3_5_moe"
		text = map[string]any{
			"model_type": "qwen3_5_moe_text", "hidden_size": 256, "moe_intermediate_size": 512,
			"shared_expert_intermediate_size": 512, "num_experts": 16, "num_experts_per_tok": 8,
		}
	}
	cfg := map[string]any{
		"model_type":   modelType,
		"quantization": quantization,
		"text_config": map[string]any{
			"num_hidden_layers":   4,
			"num_attention_heads": f.Heads, "num_key_value_heads": f.KVHeads, "head_dim": f.HeadDim,
			"linear_conv_kernel_dim": f.ConvKernel, "linear_num_key_heads": keyHeads, "linear_num_value_heads": keyHeads * ratio,
			"linear_key_head_dim": headDim, "linear_value_head_dim": headDim, "rms_norm_eps": 1e-6,
			"rope_parameters": map[string]any{"rope_theta": 10000, "partial_rotary_factor": float64(f.RopeDim) / float64(f.HeadDim)},
			"layer_types":     []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		},
	}
	for k, v := range text {
		cfg["text_config"].(map[string]any)[k] = v
	}
	js, err := json.Marshal(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), js, 0o644); err != nil {
		t.Fatal(err)
	}
	return raw.Metadata, ref, dir
}
