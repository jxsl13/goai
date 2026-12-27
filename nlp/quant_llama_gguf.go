package nlp

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

var quantProjectionFormats = [...]gguf.QuantType{
	gguf.Q8_0, gguf.Q4_0, gguf.Q4_1, gguf.Q5_0, gguf.Q5_1, gguf.Q2_K, gguf.Q3_K, gguf.Q4_K, gguf.Q5_K, gguf.Q6_K, gguf.IQ2_XXS, gguf.IQ2_XS, gguf.IQ3_XXS, gguf.IQ1_S, gguf.IQ4_NL, gguf.IQ3_S, gguf.IQ2_S, gguf.IQ4_XS, gguf.IQ1_M, gguf.TQ1_0, gguf.TQ2_0, gguf.MXFP4, gguf.Q1_0, gguf.BF16, gguf.MLX4,
}

// quantMatMulSupported reports whether QuantLinear can multiply directly from GGUF bytes.
func quantMatMulSupported(gg uint32) bool {
	return slices.Contains(quantProjectionFormats[:], gguf.QuantType(gg))
}

func llamaProjectionSupported(gg uint32) bool {
	return gg == uint32(gguf.F32) || gg == uint32(gguf.F16) || quantMatMulSupported(gg)
}

// QuantLlamaFromGGUF builds a QuantLlama from the metadata and encoded tensors
// returned by gguf.ReadRaw. It keeps both dense and quantized projections in
// their checkpoint format. GGUF stores linear weights in the same [out, in]
// block layout QuantLinear expects, so each projection's bytes are wrapped directly — NO
// transpose, NO re-quantization. Only the small, precision-sensitive pieces are dequantized to
// f32: the RMSNorm gains and the token embedding (its lookup needs a float table). An absent
// output.weight ties the LM head to token_embd. The quantized
// twin of [LlamaFromGGUF] — including the §B67 un-permute: the llama arch stores attn_q/attn_k
// in ggml's interleaved rotary row layout (the converter's permute), so the Q-block rows are
// reordered back into GoAI's split-half layout via [quantPermuteRows]/[ropeUnpermutePerm] —
// a lossless byte-range row permutation (T802), never a dequantize→requantize round-trip.
// Optional llama-arch q/k biases (F32 even in quantized files) are un-permuted the same
// way via [ropeUnpermuteVec], since the converter permutes q_proj.bias/k_proj.bias
// identically to the weights (§B67 follow-up).
func QuantLlamaFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantLlama, error) {
	return quantLlamaFromGGUF(meta, tensors, false)
}

func quantLlamaFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor, compactEmbedding bool) (*QuantLlama, error) {
	cfg, err := llamaCfgFromGGUFMeta("llama", meta)
	if err != nil {
		return nil, err
	}
	ts := make(map[string]gguf.QuantTensor, len(tensors))
	for k, v := range tensors {
		ts[k] = v
	}
	// Un-permute the llama-arch q/k rows in place via the shared helper (also used by
	// [QuantGraniteFromGGUF]) so this correctness-critical transform has ONE
	// implementation across the quantized loaders — the drift §B67 warns against.
	for l := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		if compactEmbedding && canRetainGGUFRotaryLayout(ts, p, cfg.Heads, cfg.kvHeads()) {
			continue
		}
		for _, proj := range [...]struct {
			name  string
			heads int
		}{{"attn_q.weight", cfg.Heads}, {"attn_k.weight", cfg.kvHeads()}} {
			name := p + proj.name
			if w, ok := ts[name]; ok && llamaProjectionSupported(w.GGType) {
				if err := unpermuteQuantRows(ts, name, proj.heads); err != nil {
					return nil, err
				}
			}
		}
	}
	m, err := quantLlamaArchFromGGUF("llama", meta, ts, compactEmbedding)
	if err != nil {
		return nil, err
	}
	// §B67 follow-up: llama.cpp's converter permutes q_proj.bias/k_proj.bias exactly
	// like the weights, so a bias-carrying llama-arch file (LLaMAfied-Qwen lineage)
	// stores its q/k biases interleaved too. They stay F32 in quantized files, so the
	// un-permute is a pure (lossless) float row reorder; v stays raw.
	unpermuteBias := func(name string, b *tensor.Tensor, heads int) (*tensor.Tensor, error) {
		if b == nil {
			return nil, nil
		}
		n := b.Shape()[0]
		if heads <= 0 || n%heads != 0 || (n/heads)%2 != 0 {
			return nil, fmt.Errorf("nlp: GGUF %s: length %d not heads %d × even head_dim", name, n, heads)
		}
		// Cast back: the quantized forward path applies biases in f32.
		return ropeUnpermuteVec(b, heads).Cast(b.Dtype()), nil
	}
	for l, b := range m.Blocks {
		p := fmt.Sprintf("blk.%d.", l)
		if compactEmbedding && canRetainGGUFRotaryLayout(ts, p, cfg.Heads, cfg.kvHeads()) {
			b.RotaryInterleaved = true
			continue
		}
		if b.Bq, err = unpermuteBias(p+"attn_q.bias", b.Bq, cfg.Heads); err != nil {
			return nil, err
		}
		if b.Bk, err = unpermuteBias(p+"attn_k.bias", b.Bk, cfg.kvHeads()); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func canRetainGGUFRotaryLayout(tensors map[string]gguf.QuantTensor, prefix string, heads, kvHeads int) bool {
	for _, name := range [...]string{"attn_q.bias", "attn_k.bias", "attn_q_norm.weight", "attn_k_norm.weight"} {
		if _, ok := tensors[prefix+name]; ok {
			return false
		}
	}
	q, k := tensors[prefix+"attn_q.weight"], tensors[prefix+"attn_k.weight"]
	return heads > 0 && kvHeads > 0 && len(q.Shape) == 2 && len(k.Shape) == 2 &&
		q.Shape[0] > 0 && k.Shape[0] > 0 && q.Shape[0]%heads == 0 && k.Shape[0]%kvHeads == 0 &&
		q.Shape[0]/heads == k.Shape[0]/kvHeads && q.Shape[0]/heads%2 == 0
}

// quantLlamaArchFromGGUF is the shared llama-family quantized-GGUF loader behind
// [QuantLlamaFromGGUF], [QuantQwen2FromGGUF], [QuantQwen3FromGGUF] and (after its row-slice
// unpacking) [QuantPhi3FromGGUF] — the quantized twin of
// llamaArchFromGGUF. The arch string selects the metadata key prefix; the block structure and
// tensor names are identical across the family, plus optional per-block tensors — attn_{q,k,v}.bias
// (Qwen2 family) and attn_{q,k}_norm.weight (Qwen3 per-head QK-norm) — dequantized to f32 when
// present (real quantized GGUFs store these 1-D tensors as F32; llama.cpp never block-quantizes
// them), nil (a forward no-op) otherwise.
func quantLlamaArchFromGGUF(arch string, meta map[string]any, tensors map[string]gguf.QuantTensor, compactEmbedding bool) (*QuantLlama, error) {
	cfg, err := llamaCfgFromGGUFMeta(arch, meta)
	if err != nil {
		return nil, err
	}
	if arch == "paddleocr" {
		if cfg.MRoPESections, err = checkPaddleOCRRopeSections(meta, tensors["blk.0.attn_q.weight"], cfg.Heads); err != nil {
			return nil, err
		}
	}
	if arch == "hunyuan-dense" {
		if mode, present := meta["hunyuan-dense.rope.scaling.type"]; present && mode != "none" {
			return nil, fmt.Errorf("nlp: unsupported Hunyuan Dense GGUF rotary scaling %v", mode)
		}
		if alpha := metaFloat(meta, "hunyuan-dense.rope.scaling.alpha", 0); alpha != 0 {
			heads := cfg.Heads
			headDim, err := metaOptionalPositiveInt(meta, "hunyuan-dense.attention.key_length", cfg.Dim/heads)
			if err != nil {
				return nil, err
			}
			if !(alpha > 0) || math.IsInf(alpha, 0) || headDim <= 2 {
				return nil, fmt.Errorf("nlp: invalid Hunyuan Dense rotary alpha %g or head width %d", alpha, headDim)
			}
			cfg.RopeBase *= math.Pow(alpha, float64(headDim)/float64(headDim-2))
			if math.IsInf(cfg.RopeBase, 0) {
				return nil, fmt.Errorf("nlp: Hunyuan Dense rotary base overflow")
			}
		}
	}
	layers := cfg.Layers
	head := "output.weight"
	if _, ok := tensors[head]; !ok {
		head = "token_embd.weight" // tied LM head
	}
	var unsupported []string
	checkProjection := func(name string) {
		if w, ok := tensors[name]; ok && !llamaProjectionSupported(w.GGType) {
			unsupported = append(unsupported, fmt.Sprintf("%s (ggml type %d)", name, w.GGType))
		}
	}
	for l := range layers {
		prefix := fmt.Sprintf("blk.%d.", l)
		for _, name := range [...]string{"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
			"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"} {
			checkProjection(prefix + name)
		}
	}
	checkProjection(head)
	if len(unsupported) > 0 {
		formats := append([]gguf.QuantType{gguf.F32, gguf.F16}, quantProjectionFormats[:]...)
		return nil, fmt.Errorf("nlp: GGUF unsupported projections %s. Supported ggml types %v",
			strings.Join(unsupported, ", "), formats)
	}

	// wrap a GGUF projection (quantized [out, in]) as a QuantLinear — no transpose, no requant.
	mkQ := func(name string) (*nn.QuantLinear, error) {
		qt, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("nlp: GGUF missing %s", name)
		}
		if len(qt.Shape) != 2 {
			return nil, fmt.Errorf("nlp: GGUF %s must be 2-D, got %v", name, qt.Shape)
		}
		return &nn.QuantLinear{Weight: qt.Data, QT: gguf.QuantType(qt.GGType), In: qt.Shape[1], Out: qt.Shape[0]}, nil
	}
	// dequantize a 1-D RMSNorm gain to f32.
	mkNorm := func(name string) (*nn.RMSNorm, error) {
		qt, ok := tensors[name]
		if !ok {
			return nil, fmt.Errorf("nlp: GGUF missing %s", name)
		}
		g, err := qt.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		return &nn.RMSNorm{Gamma: g, Eps: cfg.Eps}, nil
	}

	// dequantize an OPTIONAL small 1-D tensor (Qwen bias / QK-norm gain) to f32; absent → nil.
	optF32 := func(name string) (*tensor.Tensor, error) {
		qt, ok := tensors[name]
		if !ok {
			return nil, nil
		}
		t, err := qt.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		return t, nil
	}

	tok, ok := tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: GGUF missing token_embd.weight")
	}
	if len(tok.Shape) != 2 || tok.Shape[0] <= 0 || tok.Shape[1] != cfg.Dim {
		return nil, fmt.Errorf("nlp: GGUF token_embd.weight shape %v does not have %d columns", tok.Shape, cfg.Dim)
	}
	cfg.Vocab = tok.Shape[0]
	q := &QuantLlama{Config: cfg}
	if compactEmbedding {
		if err := tok.GatherRowsF32(nil, nil); err != nil {
			return nil, fmt.Errorf("nlp: GGUF token_embd.weight: %w", err)
		}
		q.mappedEmbed = &tok
	} else {
		q.TokEmb, err = tok.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF token_embd.weight: %w", err)
		}
	}
	for l := range layers {
		p := fmt.Sprintf("blk.%d.", l)
		qb := &QuantBlock{}
		if qb.AttnNorm, err = mkNorm(p + "attn_norm.weight"); err != nil {
			return nil, err
		}
		if qb.Wq, err = mkQ(p + "attn_q.weight"); err != nil {
			return nil, err
		}
		if qb.Wk, err = mkQ(p + "attn_k.weight"); err != nil {
			return nil, err
		}
		if qb.Wv, err = mkQ(p + "attn_v.weight"); err != nil {
			return nil, err
		}
		if qb.Wo, err = mkQ(p + "attn_output.weight"); err != nil {
			return nil, err
		}
		// Optional q/k/v biases (1-D f32). Qwen2/Qwen3 store them unpermuted (§R93);
		// llama-arch files store q/k INTERLEAVED — [QuantLlamaFromGGUF] un-permutes
		// them after this shared build (§B67 follow-up).
		if qb.Bq, err = optF32(p + "attn_q.bias"); err != nil {
			return nil, err
		}
		if qb.Bk, err = optF32(p + "attn_k.bias"); err != nil {
			return nil, err
		}
		if qb.Bv, err = optF32(p + "attn_v.bias"); err != nil {
			return nil, err
		}
		// Per-head Q/K norm gains ([headDim] each, f32).
		for name, dst := range map[string]**nn.RMSNorm{"attn_q_norm.weight": &qb.QNorm, "attn_k_norm.weight": &qb.KNorm} {
			g, err := optF32(p + name)
			if err != nil {
				return nil, err
			}
			if g != nil {
				*dst = &nn.RMSNorm{Gamma: g, Eps: cfg.Eps}
			}
		}
		if arch == "hunyuan-dense" {
			if qb.QNorm == nil || qb.KNorm == nil {
				return nil, fmt.Errorf("nlp: Hunyuan Dense GGUF layer %s requires query and key head normalization", p)
			}
			qb.QKNormAfterRoPE = true
		}
		if qb.FFNNorm, err = mkNorm(p + "ffn_norm.weight"); err != nil {
			return nil, err
		}
		gate, err := mkQ(p + "ffn_gate.weight")
		if err != nil {
			return nil, err
		}
		up, err := mkQ(p + "ffn_up.weight")
		if err != nil {
			return nil, err
		}
		down, err := mkQ(p + "ffn_down.weight")
		if err != nil {
			return nil, err
		}
		qb.FFN = &nn.QuantSwiGLU{Gate: gate, Up: up, Down: down}
		q.Blocks = append(q.Blocks, qb)
	}
	if q.Norm, err = mkNorm("output_norm.weight"); err != nil {
		return nil, err
	}
	if q.Out, err = mkQ(head); err != nil {
		return nil, err
	}
	return q, nil
}
