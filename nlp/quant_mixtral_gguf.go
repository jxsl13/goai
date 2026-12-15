package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// QuantMixtralFromGGUF builds a [QuantMixtral] from the metadata and STILL-QUANTIZED
// tensor map of a GGUF file (gguf.ReadRaw) — the quantized twin of [MixtralFromGGUF]: a
// llama.cpp-quantized Mixtral checkpoint loads straight into QuantLinear projections
// without ever materializing full-precision weights. Mixtral GGUFs carry
// general.architecture "llama" (llama.cpp has no separate mixtral arch) and are
// distinguished by the MoE metadata; this loader requires llama.expert_count — a dense
// llama file belongs to [QuantLlamaFromGGUF] instead.
//
// The two Mixtral on-disk conventions (verified against llama.cpp master for
// [MixtralFromGGUF]) are undone WITHOUT dequantizing, which is what makes this loader
// interesting:
//
//   - Q/K rows ARE permuted on disk (LlamaModel.permute, undo_permute=True): within
//     each head the converter moves the row at split-half position j·hd/2+i to
//     interleaved position 2i+j. That is a pure ROW permutation — whole rows move,
//     nothing mixes within a row (see ropeUnpermuteRows/gatherRows, which the float
//     loader applies to the same tensors) — and ggml block quantization is
//     row-granular (blocks never span rows; each row owns a disjoint byte range, the
//     quantSliceRows invariant). So the inverse permutation is applied directly to the
//     Q-block bytes by [quantPermuteRows]: the result is bit-identical to quantizing
//     the un-permuted float rows, with no dequantize→permute→requantize error.
//   - Experts are FUSED 3-D: blk.N.ffn_gate_exps/ffn_up_exps [E, ffn, dim] and
//     ffn_down_exps [E, dim, ffn] stack the per-expert matrices on dim 0. Expert e of
//     a row-major quantized [E, R, C] tensor is the contiguous byte range
//     [e·R·rowBytes, (e+1)·R·rowBytes) — the 3-D analog of the same row-granularity
//     argument — so [loadFusedExperts] un-fuses each expert as a lossless byte copy.
//
// The router blk.N.ffn_gate_inp.weight [E, dim] is loaded to f32 and transposed to
// [dim, E] — llama.cpp never quantizes it in real files (it is decoded here whatever
// its storage type), and [QuantMoE] documents why it must stay full-precision. Norm
// gains and the token embedding are dequantized to f32 exactly as in
// [QuantLlamaFromGGUF]; optional blk.N.attn_{q,k}_norm.weight gains (the GoAI
// round-trip extension) load into QNorm/KNorm. An absent output.weight ties the LM
// head to token_embd (which must then be quantized).
func QuantMixtralFromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantMixtral, error) {
	return quantMoEModelFromGGUF("llama", meta, tensors, false)
}

// QuantMixtralFromMappedGGUF borrows expert banks and supported embedding
// tables from a raw GGUF handle. Keep the handle open while using the model.
func QuantMixtralFromMappedGGUF(raw *gguf.RawFileHandle) (*QuantMixtral, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp: missing raw Mixtral GGUF")
	}
	return quantMoEModelFromGGUF("llama", raw.Metadata, raw.Tensors, true)
}

// QuantQwen3MoEFromMappedGGUF loads Qwen3-MoE with per-head QK normalization
// and normalized top-k routing. It borrows the expert banks and supported
// embedding tables from raw. Keep raw open while using the model.
func QuantQwen3MoEFromMappedGGUF(raw *gguf.RawFileHandle) (*QuantMixtral, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp: missing raw Qwen3-MoE GGUF")
	}
	return quantMoEModelFromGGUF("qwen3moe", raw.Metadata, raw.Tensors, true)
}

// QuantQwen2MoEFromMappedGGUF loads Qwen2-MoE attention biases, a gated
// shared expert, and routed experts with raw softmax weights. Keep raw open
// while using the model, which borrows the quantized weights.
func QuantQwen2MoEFromMappedGGUF(raw *gguf.RawFileHandle) (*QuantMixtral, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp: missing raw Qwen2-MoE GGUF")
	}
	return quantMoEModelFromGGUF("qwen2moe", raw.Metadata, raw.Tensors, true)
}

func quantMoEModelFromGGUF(arch string, meta map[string]any, tensors map[string]gguf.QuantTensor, borrowed bool) (*QuantMixtral, error) {
	lcfg, err := llamaCfgFromGGUFMeta(arch, meta)
	if err != nil {
		return nil, err
	}
	if lcfg.RopeScale != 0 {
		return nil, fmt.Errorf("nlp: %s MoE GGUF linear rotary scaling is not supported", arch)
	}
	if lcfg.YaRN != nil {
		return nil, fmt.Errorf("nlp: %s MoE GGUF YaRN rotary scaling is not supported", arch)
	}
	experts, err := metaInt(meta, arch+"."+ggufExpertCnt)
	if err != nil {
		if arch != "llama" {
			return nil, err
		}
		return nil, fmt.Errorf("nlp: not a Mixtral (MoE) GGUF — dense llama files load via QuantLlamaFromGGUF: %w", err)
	}
	cfg := MixtralConfig{
		Ctx: lcfg.Ctx, Dim: lcfg.Dim, Heads: lcfg.Heads, KVHeads: lcfg.KVHeads,
		Layers: lcfg.Layers, Hidden: lcfg.Hidden, Experts: experts, TopK: 2,
		Eps: lcfg.Eps, RopeBase: lcfg.RopeBase,
	}
	if k, e := metaInt(meta, arch+"."+ggufExpertUsed); e == nil {
		cfg.TopK = k
	}
	qwen2 := arch == "qwen2moe"
	var sharedHidden int
	var rawScale float64
	if qwen2 {
		if cfg.TopK, err = metaPositiveInt(meta, arch+"."+ggufExpertUsed); err != nil {
			return nil, err
		}
		// Earlier converters wrote only the dense FFN width.
		if cfg.Hidden, err = metaOptionalPositiveInt(meta, arch+"."+ggufExpFFLen, lcfg.Hidden/cfg.TopK); err != nil {
			return nil, err
		}
		if sharedHidden, err = metaOptionalPositiveInt(meta, arch+".expert_shared_feed_forward_length", lcfg.Hidden); err != nil {
			return nil, err
		}
		rawScale = metaFloat(meta, arch+"."+ggufExpWScale, 1)
		if rawScale == 0 {
			rawScale = 1
		}
		if !(rawScale > 0) || rawScale > math.MaxFloat32 {
			return nil, fmt.Errorf("nlp: Qwen2-MoE GGUF invalid expert weight scale %g", rawScale)
		}
	}
	if arch == "qwen3moe" {
		if cfg.Hidden, err = metaPositiveInt(meta, arch+"."+ggufExpFFLen); err != nil {
			return nil, err
		}
		if cfg.TopK, err = metaPositiveInt(meta, arch+"."+ggufExpertUsed); err != nil {
			return nil, err
		}
		if scale := metaFloat(meta, arch+"."+ggufExpWScale, 1); scale != 0 && scale != 1 {
			return nil, fmt.Errorf("nlp: Qwen3-MoE GGUF expert weights scale %g is unsupported", scale)
		}
	}
	if cfg.Experts < 1 || cfg.TopK < 1 || cfg.TopK > cfg.Experts || cfg.Hidden < 1 {
		return nil, fmt.Errorf("nlp: %s GGUF invalid expert geometry %d/%d", arch, cfg.TopK, cfg.Experts)
	}
	if cfg.Heads <= 0 || (arch != "qwen3moe" && cfg.Dim%cfg.Heads != 0) {
		return nil, fmt.Errorf("nlp: Mixtral GGUF dim %d not divisible by heads %d", cfg.Dim, cfg.Heads)
	}
	if cfg.Heads%cfg.kvHeads() != 0 {
		return nil, fmt.Errorf("nlp: %s GGUF heads %d not divisible by KV heads %d", arch, cfg.Heads, cfg.kvHeads())
	}

	get := func(name string) (gguf.QuantTensor, error) {
		qt, ok := tensors[name]
		if !ok {
			return gguf.QuantTensor{}, fmt.Errorf("nlp: GGUF missing %s", name)
		}
		return qt, nil
	}
	// wrap a GGUF projection (quantized [out, in]) as a QuantLinear — no transpose, no requant.
	wrapQ := func(name string, qt gguf.QuantTensor) (*nn.QuantLinear, error) {
		if len(qt.Shape) != 2 {
			return nil, fmt.Errorf("nlp: GGUF %s must be 2-D, got %v", name, qt.Shape)
		}
		if !quantMatMulSupported(qt.GGType) {
			return nil, fmt.Errorf("nlp: GGUF %s ggml type %d is not a quantized-matmul format", name, qt.GGType)
		}
		return &nn.QuantLinear{Weight: qt.Data, QT: gguf.QuantType(qt.GGType), In: qt.Shape[1], Out: qt.Shape[0]}, nil
	}
	mkQ := func(name string) (*nn.QuantLinear, error) {
		qt, err := get(name)
		if err != nil {
			return nil, err
		}
		return wrapQ(name, qt)
	}
	// Llama GGUF stores Q/K in rotary interleaved order. Qwen already
	// uses the split-half order consumed by the decoder.
	mkQRotary := func(name string, heads int) (*nn.QuantLinear, error) {
		if arch != "llama" {
			return mkQ(name)
		}
		qt, err := get(name)
		if err != nil {
			return nil, err
		}
		if len(qt.Shape) != 2 {
			return nil, fmt.Errorf("nlp: GGUF %s must be 2-D, got %v", name, qt.Shape)
		}
		perm, err := ropeUnpermutePerm(qt.Shape[0], heads)
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		un, err := quantPermuteRows(qt, perm)
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		return wrapQ(name, un)
	}
	// dequantize a 1-D RMSNorm gain to f32.
	mkNorm := func(name string) (*nn.RMSNorm, error) {
		qt, err := get(name)
		if err != nil {
			return nil, err
		}
		g, err := qt.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		return &nn.RMSNorm{Gamma: g, Eps: cfg.Eps}, nil
	}
	// optional small f32 gain (the QK-norm round-trip extension); absent → nil.
	optNorm := func(name string) (*nn.RMSNorm, error) {
		qt, ok := tensors[name]
		if !ok {
			return nil, nil
		}
		g, err := qt.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		return &nn.RMSNorm{Gamma: g, Eps: cfg.Eps}, nil
	}

	tok, ok := tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: GGUF missing token_embd.weight")
	}
	if len(tok.Shape) != 2 || tok.Shape[1] != cfg.Dim {
		return nil, fmt.Errorf("nlp: GGUF invalid token_embd.weight shape %v", tok.Shape)
	}
	cfg.Vocab = tok.Shape[0]
	q := &QuantMixtral{Config: cfg}
	if borrowed && tok.GatherRowsF32(nil, nil) == nil {
		q.mappedEmbedding = &tok
	} else {
		q.TokEmb, err = tok.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF token_embd.weight: %w", err)
		}
	}
	for l := range cfg.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		qb := &QuantMixtralBlock{}
		if qb.AttnNorm, err = mkNorm(p + "attn_norm.weight"); err != nil {
			return nil, err
		}
		if qb.Wq, err = mkQRotary(p+"attn_q.weight", cfg.Heads); err != nil {
			return nil, err
		}
		if qb.Wk, err = mkQRotary(p+"attn_k.weight", cfg.kvHeads()); err != nil {
			return nil, err
		}
		if qb.Wv, err = mkQ(p + "attn_v.weight"); err != nil {
			return nil, err
		}
		if qb.Wo, err = mkQ(p + "attn_output.weight"); err != nil {
			return nil, err
		}
		if qb.QNorm, err = optNorm(p + "attn_q_norm.weight"); err != nil {
			return nil, err
		}
		if qb.KNorm, err = optNorm(p + "attn_k_norm.weight"); err != nil {
			return nil, err
		}
		if arch == "qwen3moe" {
			headDim := qb.Wq.Out / cfg.Heads
			if headDim < 2 || headDim%2 != 0 || qb.Wq.Out != cfg.Heads*headDim ||
				qb.Wq.In != cfg.Dim || qb.Wk.In != cfg.Dim || qb.Wv.In != cfg.Dim ||
				qb.Wk.Out != cfg.kvHeads()*headDim || qb.Wv.Out != qb.Wk.Out ||
				qb.Wo.In != qb.Wq.Out || qb.Wo.Out != cfg.Dim ||
				qb.QNorm == nil || qb.KNorm == nil ||
				qb.QNorm.Gamma.Ndim() != 1 || qb.KNorm.Gamma.Ndim() != 1 ||
				qb.QNorm.Gamma.Numel() != headDim || qb.KNorm.Gamma.Numel() != headDim ||
				(l > 0 && qb.Wq.Out != q.Blocks[0].Wq.Out) {
				return nil, fmt.Errorf("nlp: Qwen3-MoE GGUF layer %d has inconsistent attention geometry", l)
			}
			if l == 0 {
				for _, key := range []string{ggufKeyLen, ggufValLen, ggufRopeDim} {
					width, err := metaOptionalPositiveInt(meta, arch+"."+key, headDim)
					if err != nil || width != headDim {
						return nil, fmt.Errorf("nlp: Qwen3-MoE GGUF %s disagrees with head width %d", key, headDim)
					}
				}
			}
		}
		if qb.FFNNorm, err = mkNorm(p + "ffn_norm.weight"); err != nil {
			return nil, err
		}
		if qb.MoE, err = quantMoEFromGGUF(cfg, tensors, p, borrowed); err != nil {
			return nil, err
		}
		if qwen2 {
			if err := loadQuantQwen2MoEBlock(qb, cfg, p, sharedHidden, rawScale, tensors, mkQ); err != nil {
				return nil, err
			}
		}
		q.Blocks = append(q.Blocks, qb)
	}
	if q.Norm, err = mkNorm("output_norm.weight"); err != nil {
		return nil, err
	}
	head := "output.weight"
	if _, ok := tensors[head]; !ok {
		head = "token_embd.weight" // tied LM head
	}
	if q.Out, err = mkQ(head); err != nil {
		return nil, err
	}
	return q, nil
}

func loadQuantQwen2MoEBlock(block *QuantMixtralBlock, cfg MixtralConfig, prefix string, sharedHidden int,
	rawScale float64, tensors map[string]gguf.QuantTensor, projection func(string) (*nn.QuantLinear, error),
) error {
	headDim := cfg.Dim / cfg.Heads
	kvWidth := cfg.kvHeads() * headDim
	if headDim%2 != 0 || block.Wq.In != cfg.Dim || block.Wq.Out != cfg.Dim ||
		block.Wk.In != cfg.Dim || block.Wk.Out != kvWidth || block.Wv.In != cfg.Dim || block.Wv.Out != kvWidth ||
		block.Wo.In != cfg.Dim || block.Wo.Out != cfg.Dim {
		return fmt.Errorf("nlp: Qwen2-MoE GGUF %s has inconsistent attention geometry", prefix)
	}
	for _, bias := range [...]struct {
		name  string
		dst   **tensor.Tensor
		width int
	}{
		{"attn_q.bias", &block.Bq, cfg.Dim},
		{"attn_k.bias", &block.Bk, kvWidth},
		{"attn_v.bias", &block.Bv, kvWidth},
	} {
		name := prefix + bias.name
		if qt, ok := tensors[name]; ok {
			if len(qt.Shape) != 1 || qt.Shape[0] != bias.width {
				return fmt.Errorf("nlp: GGUF %s shape %v, want [%d]", name, qt.Shape, bias.width)
			}
			value, err := qt.Dequantize()
			if err != nil {
				return fmt.Errorf("nlp: GGUF %s: %w", name, err)
			}
			*bias.dst = value
		}
	}
	if err := loadQuantSharedExpert(block.MoE, prefix, cfg.Dim, sharedHidden, tensors, projection); err != nil {
		return err
	}
	block.MoE.RawWeightsScale = rawScale
	return nil
}

func loadQuantSharedExpert(moe *QuantMoE, prefix string, dim, hidden int,
	tensors map[string]gguf.QuantTensor, projection func(string) (*nn.QuantLinear, error),
) error {
	shared := &nn.QuantSwiGLU{}
	for _, part := range [...]struct {
		name string
		dst  **nn.QuantLinear
	}{
		{"ffn_gate_shexp.weight", &shared.Gate},
		{"ffn_up_shexp.weight", &shared.Up},
		{"ffn_down_shexp.weight", &shared.Down},
	} {
		weight, err := projection(prefix + part.name)
		if err != nil {
			return err
		}
		*part.dst = weight
	}
	if shared.Gate.In != dim || shared.Gate.Out != hidden ||
		shared.Up.In != dim || shared.Up.Out != hidden ||
		shared.Down.In != hidden || shared.Down.Out != dim {
		return fmt.Errorf("nlp: GGUF %s has inconsistent shared expert geometry", prefix)
	}
	name := prefix + "ffn_gate_inp_shexp.weight"
	gate, ok := tensors[name]
	if !ok {
		return fmt.Errorf("nlp: GGUF missing %s", name)
	}
	if len(gate.Shape) != 1 || gate.Shape[0] != dim {
		return fmt.Errorf("nlp: GGUF %s shape %v, want [%d]", name, gate.Shape, dim)
	}
	g, err := gate.Dequantize()
	if err != nil {
		return fmt.Errorf("nlp: GGUF %s: %w", name, err)
	}
	if moe.SharedGate, err = g.Reshape(tensor.Shape{dim, 1}); err != nil {
		return err
	}
	moe.Shared = shared
	return nil
}

// quantMoEFromGGUF builds one block's [QuantMoE] from the GGUF router ([E, dim], loaded
// f32 — never quantized in real files, see [QuantMoE]) and the fused quantized expert
// tensors (gate/up [E, ffn, dim], down [E, dim, ffn]), un-fusing each expert with
// [loadFusedExperts] preserves the quantized bytes.
func quantMoEFromGGUF(cfg MixtralConfig, tensors map[string]gguf.QuantTensor, p string, borrowed bool) (*QuantMoE, error) {
	router, ok := tensors[p+"ffn_gate_inp.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: GGUF missing %sffn_gate_inp.weight", p)
	}
	if len(router.Shape) != 2 || router.Shape[0] != cfg.Experts || router.Shape[1] != cfg.Dim {
		return nil, fmt.Errorf("nlp: MoE GGUF %sffn_gate_inp.weight shape %v, want [%d, %d]",
			p, router.Shape, cfg.Experts, cfg.Dim)
	}
	weights, err := decodeRouterWeights(router)
	if err != nil {
		return nil, fmt.Errorf("nlp: GGUF %sffn_gate_inp.weight: %w", p, err)
	}
	moe := &QuantMoE{Router: weights, TopK: cfg.TopK}

	var exps [3]gguf.QuantTensor
	for i, name := range expertWeightNames {
		qt, ok := tensors[p+name]
		if !ok {
			return nil, fmt.Errorf("nlp: GGUF missing %s%s", p, name)
		}
		if len(qt.Shape) != 3 {
			return nil, fmt.Errorf("nlp: Mixtral GGUF %s%s must be fused 3-D, got %v", p, name, qt.Shape)
		}
		if qt.Shape[0] != cfg.Experts {
			return nil, fmt.Errorf("nlp: MoE GGUF %s%s has %d experts, metadata says %d",
				p, name, qt.Shape[0], cfg.Experts)
		}
		if !quantMatMulSupported(qt.GGType) {
			return nil, fmt.Errorf("nlp: GGUF %s%s ggml type %d is not a quantized-matmul format", p, name, qt.GGType)
		}
		exps[i] = qt
	}
	moe.Experts, err = loadFusedExperts(p, exps, cfg.Dim, cfg.Hidden, borrowed)
	if err != nil {
		return nil, err
	}
	return moe, nil
}

// ropeUnpermutePerm builds the row permutation ropeUnpermuteRows applies as an explicit
// index map: perm[dst] = src over rows = heads·hd, with dst split-half position
// q = j·hd/2 + i sourced from interleaved position 2i + j within each head — the exact
// inverse of llama.cpp's LlamaModel.permute. Returns an error (not a panic — this runs
// on untrusted file geometry) when rows is not divisible into heads of even width.
func ropeUnpermutePerm(rows, heads int) ([]int, error) {
	if heads <= 0 || rows%heads != 0 || (rows/heads)%2 != 0 {
		return nil, fmt.Errorf("rope row permute needs rows %d divisible by heads %d with even head_dim", rows, heads)
	}
	hd := rows / heads
	perm := make([]int, rows)
	for h := range heads {
		base := h * hd
		for q := range hd {
			j, i := q/(hd/2), q%(hd/2)
			perm[base+q] = base + 2*i + j
		}
	}
	return perm, nil
}

// quantPermuteRows reorders the ROWS of a 2-D QuantTensor by perm (perm[dst] = src)
// WITHOUT dequantizing — the row-permutation sibling of [quantSliceRows], and exact by
// the same argument: ggml block quantization is row-granular (blocks run along the
// input dimension and never span rows; a row width that is not a block multiple is
// rejected, the invariant gguf.QMatMul enforces), so each row owns a disjoint,
// self-contained byte range of scale+quant blocks and moving rows is moving byte
// ranges. The result is bit-identical to quantizing the row-permuted float matrix —
// which is what lets [QuantMixtralFromGGUF] undo llama.cpp's q/k rope permute on the
// quantized bytes with zero added error. perm must be a permutation of [0, rows).
func quantPermuteRows(qt gguf.QuantTensor, perm []int) (gguf.QuantTensor, error) {
	if len(qt.Shape) != 2 {
		return gguf.QuantTensor{}, fmt.Errorf("row-permute needs a 2-D tensor, got shape %v", qt.Shape)
	}
	rows, cols := qt.Shape[0], qt.Shape[1]
	if len(perm) != rows {
		return gguf.QuantTensor{}, fmt.Errorf("row-permute has %d indices for %d rows", len(perm), rows)
	}
	rowBytes, err := quantRowBytes(qt.GGType, len(qt.Data), rows, cols)
	if err != nil {
		return gguf.QuantTensor{}, err
	}
	data := make([]byte, len(qt.Data))
	seen := make([]bool, rows)
	for dst, src := range perm {
		if src < 0 || src >= rows || seen[src] {
			return gguf.QuantTensor{}, fmt.Errorf("row-permute index %d is not a permutation of [0,%d)", src, rows)
		}
		seen[src] = true
		copy(data[dst*rowBytes:(dst+1)*rowBytes], qt.Data[src*rowBytes:(src+1)*rowBytes])
	}
	return gguf.QuantTensor{Data: data, GGType: qt.GGType, Shape: tensor.Shape{rows, cols}}, nil
}

// quantRowBytes returns the byte size of one cols-wide row of a block-quantized tensor
// (rows × cols logical elements stored in dataLen bytes), validating the row-granularity
// invariant the quantized slice/permute primitives rely on: cols must be a whole number
// of ggml blocks, so no block spans two rows.
func quantRowBytes(ggType uint32, dataLen, rows, cols int) (int, error) {
	be, err := ggBlockElems(ggType)
	if err != nil {
		return 0, err
	}
	if cols <= 0 || cols%be != 0 {
		return 0, fmt.Errorf("row width %d not a multiple of the %d-element block — blocks would span rows", cols, be)
	}
	totalBlocks := rows * (cols / be)
	if totalBlocks <= 0 || dataLen%totalBlocks != 0 {
		return 0, fmt.Errorf("%d data bytes not divisible into %d blocks", dataLen, totalBlocks)
	}
	return cols / be * (dataLen / totalBlocks), nil
}
