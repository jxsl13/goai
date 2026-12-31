package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// QuantNemotronFromGGUF builds a [QuantNemotron] from the metadata and STILL-QUANTIZED
// tensor map of a GGUF file whose general.architecture is "nemotron" (gguf.ReadRaw) —
// the quantized twin of [NemotronFromGGUF]: a llama.cpp-quantized Nemotron checkpoint
// loads straight into QuantLinear projections without ever materializing
// full-precision weights. The config comes from the same nemotron.* metadata keys as
// the float loader (shared [nemotronCfgFromGGUFMeta] — epsilon under
// attention.layer_norm_epsilon, the full-LayerNorm key; rope.dimension_count →
// RotaryDim, the ROTATED CHANNEL COUNT of the partial rotary; rope-scaling files
// rejected) and the weights from the same token_embd / blk.N.* / output_norm / output
// tensor names.
//
// The nemotron conventions documented at [NemotronFromGGUF] carry over unchanged to
// the quantized path:
//
//   - LayerNorm1P is stored PRE-FOLDED on disk — do NOT add 1 again: the converter's
//     modify_tensors adds +1 to every norm weight, so the GGUF γ is already the
//     effective (1 + hf_weight) gain — the same folded form [QuantNemotron] carries —
//     and is COPIED DIRECTLY, with the bias β alongside. attn_norm, ffn_norm and
//     output_norm are each a REQUIRED weight+bias pair; both 1-D vectors are F32 in
//     real quantized files (llama.cpp never block-quantizes 1-D tensors) and decode to
//     the f32 γ/β the quantized forward's f32 activations need.
//   - PURE RENAME, NO q/k row permutation (NEOX split-half partial RoPE on the stored
//     layout): each 2-D projection's Q-block bytes are wrapped directly as an
//     [nn.QuantLinear] — GGUF's [out, in] row layout is exactly what QuantLinear
//     consumes. No transpose, no re-quantization, no [unpermuteQuantRows].
//   - NO projection biases: nemotron.cpp loads attn_{q,k,v}/attn_output/ffn_up/
//     ffn_down biases as optional and APPLIES them when present; [QuantNemotron]
//     carries none (attention_bias=false, mlp_bias=false, the converter writes none),
//     so ANY of them present is REJECTED rather than silently dropped.
//   - ReLU² MLP, no gate: only ffn_up/ffn_down exist (no FFN_GATE in the arch's
//     tensor table) — down(relu²(up(x))).
//   - Packed attn_qkv accepted: like llama.cpp's create_tensor_qkv (and the float
//     loader), a fused blk.N.attn_qkv rows [q; k; v] replaces the split tensors. The
//     quantized weight is unpacked WITHOUT dequantizing via [quantSliceRows] at the
//     same row offsets (0, dim, dim + kv·headDim) — ggml blocks are row-granular, so
//     the row slice is bit-identical to quantizing the split projections directly.
//   - UNTIED head: output.weight is REQUIRED (no tied-embedding fallback in the
//     nemotron architecture) and must be stored in a quantized-matmul format.
//     token_embd feeds the f32 lookup table via dequantization, whatever its storage
//     type (real quantized files may keep it F16/F32 or quantized).
func QuantNemotronFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantNemotron, error) {
	return quantNemotronFromGGUF(meta, tensors, false)
}

// QuantNemotronFromMappedGGUF keeps the token embedding in GGUF storage
// and decodes only the requested rows. Keep raw open until the model closes.
func QuantNemotronFromMappedGGUF(raw *gguf.RawFileHandle) (*QuantNemotron, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp: missing Nemotron GGUF")
	}
	return quantNemotronFromGGUF(raw.Metadata, raw.Tensors, true)
}

func quantNemotronFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor, mapped bool) (*QuantNemotron, error) {
	cfg, err := nemotronCfgFromGGUFMeta(meta)
	if err != nil {
		return nil, err
	}
	if cfg.Dim <= 0 || cfg.Dim > math.MaxInt32/3 || cfg.Hidden <= 0 || cfg.Hidden > math.MaxInt32 || cfg.Layers <= 0 || cfg.Layers > len(tensors) || cfg.Ctx <= 0 ||
		cfg.KVHeads <= 0 || cfg.Heads%cfg.KVHeads != 0 || cfg.RotaryDim <= 0 || cfg.RotaryDim > cfg.HeadDim || cfg.RotaryDim%2 != 0 ||
		!(cfg.Eps > 0 && cfg.Eps <= math.MaxFloat32 && cfg.RopeBase > 0 && cfg.RopeBase <= math.MaxFloat32) {
		return nil, fmt.Errorf("nlp: invalid Nemotron GGUF geometry or normalization")
	}
	dim, kvSize := cfg.Dim, cfg.kvHeads()*cfg.HeadDim

	// wrap a GGUF projection (quantized [out, in]) as a QuantLinear — no transpose, no requant.
	mkQ := func(name string, qt gguf.QuantTensor) (*nn.QuantLinear, error) {
		if len(qt.Shape) != 2 {
			return nil, fmt.Errorf("nlp: GGUF %s must be 2-D, got %v", name, qt.Shape)
		}
		if err := qt.GatherRowsF32(nil, nil); err != nil {
			return nil, fmt.Errorf("nlp: Nemotron %s: %w", name, err)
		}
		if !quantMatMulSupported(qt.GGType) {
			return nil, fmt.Errorf("nlp: GGUF %s ggml type %d is not a quantized-matmul format", name, qt.GGType)
		}
		return &nn.QuantLinear{Weight: qt.Data, QT: gguf.QuantType(qt.GGType), In: qt.Shape[1], Out: qt.Shape[0]}, nil
	}
	// decode a REQUIRED small 1-D tensor (norm γ / norm β — F32 in real files) to f32.
	mkVec := func(name string) (*tensor.Tensor, error) {
		qt, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("nlp: GGUF missing %s", name)
		}
		if !slices.Equal(qt.Shape, tensor.Shape{dim}) {
			return nil, fmt.Errorf("nlp: Nemotron %s shape %v, want [%d]", name, qt.Shape, dim)
		}
		v, err := qt.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		return v, nil
	}
	// LayerNorm1P from a REQUIRED weight+bias pair — γ is the converter's pre-folded
	// (1 + hf_weight) gain, copied directly (no re-fold); the quantized twin of
	// [layerNormFromGGUF].
	mkLN := func(prefix string) (*nn.LayerNorm, error) {
		g, err := mkVec(prefix + ".weight")
		if err != nil {
			return nil, err
		}
		b, err := mkVec(prefix + ".bias")
		if err != nil {
			return nil, err
		}
		return &nn.LayerNorm{Gamma: g, Beta: b, Eps: cfg.Eps}, nil
	}

	tok, ok := tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: GGUF missing token_embd.weight")
	}
	if len(tok.Shape) != 2 || tok.Shape[0] < 1 || tok.Shape[0] > math.MaxInt32 || tok.Shape[1] != dim {
		return nil, fmt.Errorf("nlp: invalid Nemotron embedding shape %v", tok.Shape)
	}
	cfg.Vocab = tok.Shape[0]
	q := &QuantNemotron{Config: cfg}
	if mapped {
		if err := tok.GatherRowsF32(nil, nil); err != nil {
			return nil, fmt.Errorf("nlp: token_embd.weight: %w", err)
		}
		q.mappedEmbed = &tok
	} else if q.TokEmb, err = tok.Dequantize(); err != nil {
		return nil, fmt.Errorf("nlp: GGUF token_embd.weight: %w", err)
	}
	for l := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		// Reject the optional projection biases GoAI's Nemotron form cannot represent
		// (llama.cpp loads all of these as TENSOR_NOT_REQUIRED and applies them).
		for _, unsupported := range []string{
			"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_qkv.bias",
			"attn_output.bias", "ffn_up.bias", "ffn_down.bias",
		} {
			if _, ok := tensors[p+unsupported]; ok {
				return nil, fmt.Errorf("nlp: Nemotron GGUF carries %s%s; GoAI's Nemotron implements only the attention_bias=false, mlp_bias=false form", p, unsupported)
			}
		}
		qb := &QuantNemotronBlock{}
		if qkv, ok := tensors[p+"attn_qkv.weight"]; ok {
			// Fused form (create_tensor_qkv's alternative layout): rows [q; k; v],
			// unpacked losslessly by quantized row-slice at the float loader's offsets.
			if !slices.Equal(qkv.Shape, tensor.Shape{dim + 2*kvSize, dim}) {
				return nil, fmt.Errorf("nlp: Nemotron GGUF %sattn_qkv.weight shape %v, want [%d, in] = [dim+2·kv·hd, in]",
					p, qkv.Shape, dim+2*kvSize)
			}
			for _, part := range []struct {
				w      **nn.QuantLinear
				r0, r1 int
			}{
				{&qb.Wq, 0, dim},
				{&qb.Wk, dim, dim + kvSize},
				{&qb.Wv, dim + kvSize, dim + 2*kvSize},
			} {
				s, err := quantSliceRows(qkv, part.r0, part.r1)
				if err != nil {
					return nil, fmt.Errorf("nlp: Nemotron GGUF %sattn_qkv.weight: %w", p, err)
				}
				if *part.w, err = mkQ(p+"attn_qkv.weight", s); err != nil {
					return nil, err
				}
			}
		} else {
			proj := func(name string) (*nn.QuantLinear, error) {
				qt, ok := tensors[p+name]
				if !ok {
					return nil, fmt.Errorf("nlp: GGUF missing %s%s", p, name)
				}
				return mkQ(p+name, qt)
			}
			if qb.Wq, err = proj("attn_q.weight"); err != nil {
				return nil, err
			}
			if qb.Wk, err = proj("attn_k.weight"); err != nil {
				return nil, err
			}
			if qb.Wv, err = proj("attn_v.weight"); err != nil {
				return nil, err
			}
		}
		proj := func(name string) (*nn.QuantLinear, error) {
			qt, ok := tensors[p+name]
			if !ok {
				return nil, fmt.Errorf("nlp: GGUF missing %s%s", p, name)
			}
			return mkQ(p+name, qt)
		}
		if qb.Wo, err = proj("attn_output.weight"); err != nil {
			return nil, err
		}
		if qb.Wup, err = proj("ffn_up.weight"); err != nil {
			return nil, err
		}
		if qb.Wdown, err = proj("ffn_down.weight"); err != nil {
			return nil, err
		}
		if qb.InputNorm, err = mkLN(p + "attn_norm"); err != nil {
			return nil, err
		}
		if qb.PostAttnNorm, err = mkLN(p + "ffn_norm"); err != nil {
			return nil, err
		}
		for _, proj := range []struct {
			name    string
			w       *nn.QuantLinear
			out, in int
		}{
			{"attn_q", qb.Wq, dim, dim}, {"attn_k", qb.Wk, kvSize, dim}, {"attn_v", qb.Wv, kvSize, dim},
			{"attn_output", qb.Wo, dim, dim}, {"ffn_up", qb.Wup, cfg.Hidden, dim}, {"ffn_down", qb.Wdown, dim, cfg.Hidden},
		} {
			if proj.w.Out != proj.out || proj.w.In != proj.in {
				return nil, fmt.Errorf("nlp: Nemotron %s%s shape [%d %d], want [%d %d]", p, proj.name, proj.w.Out, proj.w.In, proj.out, proj.in)
			}
		}
		q.Blocks = append(q.Blocks, qb)
	}
	if q.Norm, err = mkLN("output_norm"); err != nil {
		return nil, err
	}
	head, ok := tensors["output.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: GGUF missing output.weight (the nemotron architecture's LM head is untied and required)")
	}
	if !slices.Equal(head.Shape, tensor.Shape{cfg.Vocab, dim}) {
		return nil, fmt.Errorf("nlp: invalid Nemotron output shape %v", head.Shape)
	}
	if q.Out, err = mkQ("output.weight", head); err != nil {
		return nil, err
	}
	return q, nil
}
