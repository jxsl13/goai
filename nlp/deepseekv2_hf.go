package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// DeepSeekV2FromHF builds a [DeepSeekV2] from a Hugging Face DeepseekV2ForCausalLM tensor
// map, in either FFN configuration: the first cfg.FirstKDense layers load a dense SwiGLU
// (mlp.gate_proj/up_proj/down_proj) and every later layer loads a DeepSeekMoE (see
// [loadDeepSeekMoE]). With FirstKDense ≥ num_layers (or NRoutedExperts = 0) every layer is
// dense — the MLA-only variant. The MLA geometry that is not derivable from the tensors
// (Heads, QLoraRank, KVLoraRank, QKNope, QKRope, VHead, Eps, RopeBase, Ctx, SoftmaxScale, YaRN)
// and the MoE geometry (FirstKDense, NRoutedExperts, NSharedExperts, TopK, MoEHidden,
// RoutedScale) come from config.json and are passed in cfg; Vocab, Dim, Layers and the
// dense FFN width are inferred from the tensors. HF stores each projection as torch
// [out, in]; GoAI wants [in, out], so every weight is transposed.
//
// DeepSeek-V2 rotates its decoupled q_pe/k_pe with the interleaved (view_as_complex)
// convention. To reproduce that with GoAI's split-half OpRoPE, the pe rows of q_b_proj (per
// head) and the k_pe rows of kv_a_proj_with_mqa are de-interleaved at load (see
// [deinterleaveRoPE]); every other weight is transposed as-is.
func DeepSeekV2FromHF(ts map[string]*tensor.Tensor, cfg DeepSeekV2Config) (*DeepSeekV2, error) {
	tok, ok := ts["model.embed_tokens.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: HF DeepSeekV2 missing model.embed_tokens.weight")
	}
	if tok.Ndim() != 2 {
		return nil, fmt.Errorf("nlp: model.embed_tokens.weight must be 2-D, got %v", tok.Shape())
	}
	cfg.Vocab, cfg.Dim = tok.Shape()[0], tok.Shape()[1]
	if err := cfg.ValidateRoPE(); err != nil {
		return nil, err
	}
	if cfg.Heads <= 0 {
		return nil, fmt.Errorf("nlp: DeepSeekV2FromHF needs cfg.Heads")
	}
	if cfg.QLoraRank < 0 || cfg.KVLoraRank <= 0 || cfg.QKNope <= 0 || cfg.QKRope <= 0 || cfg.VHead <= 0 {
		return nil, fmt.Errorf("nlp: invalid DeepSeek-V2 projection dimensions")
	}

	layers := 0
	for {
		if _, ok := ts[fmt.Sprintf("model.layers.%d.input_layernorm.weight", layers)]; !ok {
			break
		}
		layers++
	}
	if layers == 0 {
		return nil, fmt.Errorf("nlp: HF DeepSeekV2 has no decoder layers")
	}
	cfg.Layers = layers
	if gate, ok := ts["model.layers.0.mlp.gate_proj.weight"]; ok {
		cfg.FFN = gate.Shape()[0]
	}

	m := &DeepSeekV2{Config: cfg, TokEmb: cloneF64(tok)}
	//perfscan:ignore PS3060 model-load layer loop, cold
	for l := range layers {
		p := fmt.Sprintf("model.layers.%d.", l)
		g := func(name string) (*tensor.Tensor, error) {
			t, ok := ts[p+name]
			if !ok {
				return nil, fmt.Errorf("nlp: HF DeepSeekV2 missing %s%s", p, name)
			}
			return t, nil
		}
		wkvA, err := g("self_attn.kv_a_proj_with_mqa.weight")
		if err != nil {
			return nil, err
		}
		kvaNorm, err := g("self_attn.kv_a_layernorm.weight")
		if err != nil {
			return nil, err
		}
		wkvB, err := g("self_attn.kv_b_proj.weight")
		if err != nil {
			return nil, err
		}
		wo, err := g("self_attn.o_proj.weight")
		if err != nil {
			return nil, err
		}
		inNorm, err := g("input_layernorm.weight")
		if err != nil {
			return nil, err
		}
		postAttn, err := g("post_attention_layernorm.weight")
		if err != nil {
			return nil, err
		}
		// FFN sublayer: dense SwiGLU for the first FirstKDense layers, else a DeepSeekMoE.
		var dense *nn.SwiGLU
		var moe *nn.DeepSeekMoE
		if l < cfg.FirstKDense || cfg.NRoutedExperts <= 0 {
			gate, err := g("mlp.gate_proj.weight")
			if err != nil {
				return nil, err
			}
			up, err := g("mlp.up_proj.weight")
			if err != nil {
				return nil, err
			}
			down, err := g("mlp.down_proj.weight")
			if err != nil {
				return nil, err
			}
			dense = swiGLUFromGGUF(gate, up, down)
		} else {
			if moe, err = loadDeepSeekMoE(ts, p+"mlp.", cfg); err != nil {
				return nil, err
			}
		}
		kvaPerm := deinterleaveRoPE(wkvA, 1, cfg.KVLoraRank+cfg.QKRope, cfg.KVLoraRank, cfg.QKRope)

		block := &DeepSeekV2Block{
			InputNorm:    rmsFromGGUF(inNorm, cfg.Eps),
			WkvA:         transpose2D(kvaPerm),
			KvANorm:      rmsFromGGUF(kvaNorm, cfg.Eps),
			WkvB:         transpose2D(wkvB),
			Wo:           transpose2D(wo),
			PostAttnNorm: rmsFromGGUF(postAttn, cfg.Eps),
			Dense:        dense,
			MoE:          moe,
		}
		if err := block.loadQuery(cfg, ts, p+"self_attn.", deepSeekQueryNames{
			direct: "q_proj.weight", down: "q_a_proj.weight", norm: "q_a_layernorm.weight", up: "q_b_proj.weight",
		}); err != nil {
			return nil, err
		}
		m.Blocks = append(m.Blocks, block)
	}
	norm, ok := ts["model.norm.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: HF DeepSeekV2 missing model.norm.weight")
	}
	m.FinalNorm = rmsFromGGUF(norm, cfg.Eps)
	head, ok := ts["lm_head.weight"]
	if !ok {
		return nil, fmt.Errorf("nlp: HF DeepSeekV2 missing lm_head.weight (untied)")
	}
	m.LmHead = transpose2D(head) // [vocab,dim] → [dim,vocab]
	return m, nil
}

// loadDeepSeekMoE builds an [nn.DeepSeekMoE] from a HF DeepseekV2Moe layer's tensors under
// prefix (e.g. "model.layers.1.mlp."). It captures transformers 5.x's FUSED expert layout:
//
//   - Routed experts: mlp.experts.gate_up_proj [E, 2·MoEHidden, dim] and
//     mlp.experts.down_proj [E, dim, MoEHidden] — a single 3-D tensor for the whole bank,
//     NOT per-expert mlp.experts.J.{gate,up,down}_proj. Expert j's gate_up_proj[j] rows split
//     [0:MoEHidden]=gate_proj, [MoEHidden:2·MoEHidden]=up_proj (matching torch's
//     linear(x, gate_up_proj[j]).chunk(2)); each expert becomes one nn.SwiGLU.
//   - Shared experts: mlp.shared_experts.{gate,up,down}_proj.weight — a SINGLE SwiGLU of
//     width NSharedExperts·MoEHidden (transformers fuses the n_shared experts into one MLP).
//   - Router: mlp.gate.weight [E, dim], no bias.
//
// The weights are held in an nn.DeepSeekMoE; the mixture itself is combined by
// [DeepSeekV2.moeFFN] (raw-softmax top-k, no renormalization) rather than the type's own
// renormalizing Forward — see moeFFN for why.
func loadDeepSeekMoE(ts map[string]*tensor.Tensor, prefix string, cfg DeepSeekV2Config) (*nn.DeepSeekMoE, error) {
	if cfg.TopK <= 0 || cfg.TopK > cfg.NRoutedExperts || cfg.MoEHidden <= 0 {
		return nil, fmt.Errorf("nlp: DeepSeekV2 MoE needs 0 < TopK ≤ NRoutedExperts and MoEHidden > 0 (got %d, %d, %d)", cfg.TopK, cfg.NRoutedExperts, cfg.MoEHidden)
	}
	get := func(name string) (*tensor.Tensor, error) {
		t, ok := ts[prefix+name]
		if !ok {
			return nil, fmt.Errorf("nlp: HF DeepSeekV2 MoE missing %s%s", prefix, name)
		}
		return t, nil
	}
	// Router: gate.weight [E, dim] → GoAI Linear.W [dim, E], no bias.
	gate, err := get("gate.weight")
	if err != nil {
		return nil, err
	}

	// Routed experts: unfuse the 3-D gate_up_proj / down_proj into E per-expert SwiGLUs.
	gateUp, err := get("experts.gate_up_proj") // [E, 2·MoEHidden, dim]
	if err != nil {
		return nil, err
	}
	down, err := get("experts.down_proj") // [E, dim, MoEHidden]
	if err != nil {
		return nil, err
	}
	e, inter := cfg.NRoutedExperts, cfg.MoEHidden
	if gateUp.Ndim() != 3 || gateUp.Shape()[0] != e || gateUp.Shape()[1] != 2*inter {
		return nil, fmt.Errorf("nlp: experts.gate_up_proj shape %v != [%d,%d,dim]", gateUp.Shape(), e, 2*inter)
	}
	if down.Ndim() != 3 || down.Shape()[0] != e || down.Shape()[2] != inter {
		return nil, fmt.Errorf("nlp: experts.down_proj shape %v != [%d,dim,%d]", down.Shape(), e, inter)
	}
	experts := make([]*nn.SwiGLU, e)
	for j := range e {
		gu, err := slice3D(gateUp, j) // [2·MoEHidden, dim] (torch [out,in])
		if err != nil {
			return nil, err
		}
		gj, err := gu.Slice(0, 0, inter) // gate_proj rows
		if err != nil {
			return nil, err
		}
		uj, err := gu.Slice(0, inter, 2*inter) // up_proj rows
		if err != nil {
			return nil, err
		}
		dj, err := slice3D(down, j) // [dim, MoEHidden] (torch [out,in])
		if err != nil {
			return nil, err
		}
		experts[j] = swiGLUFromGGUF(gj, uj, dj) // transposes each into GoAI [in,out]
	}

	// Shared experts: one fused SwiGLU of width NSharedExperts·MoEHidden.
	sg, err := get("shared_experts.gate_proj.weight")
	if err != nil {
		return nil, err
	}
	su, err := get("shared_experts.up_proj.weight")
	if err != nil {
		return nil, err
	}
	sd, err := get("shared_experts.down_proj.weight")
	if err != nil {
		return nil, err
	}

	return &nn.DeepSeekMoE{
		Shared: []*nn.SwiGLU{swiGLUFromGGUF(sg, su, sd)},
		Routed: &nn.SparseMoE{
			Router:  &nn.Linear{W: transpose2D(gate)}, // no bias (DeepseekV2TopkRouter)
			Experts: experts,
			TopK:    cfg.TopK,
		},
	}, nil
}

// slice3D extracts index j along axis 0 of a 3-D tensor as a contiguous 2-D [d1,d2] tensor.
func slice3D(t *tensor.Tensor, j int) (*tensor.Tensor, error) {
	v, err := t.Slice(0, j, j+1) // [1, d1, d2]
	if err != nil {
		return nil, err
	}
	return v.Contiguous().Reshape(tensor.Shape{t.Shape()[1], t.Shape()[2]})
}

// deinterleaveRoPE reorders the ROWS of a torch [out, in] projection weight so that GoAI's
// split-half OpRoPE reproduces DeepSeek-V2's interleaved (view_as_complex) rotary on the pe
// sub-block. The output rows are grouped into `heads` blocks of `block` rows each; within
// each block the `ropeDim` rows starting at `peOffset` are regrouped from interleaved
// (0,1,2,3,…) into split-half order (evens first, then odds): the row at offset peOffset+i
// takes the original peOffset+2i, and peOffset+(i+ropeDim/2) takes peOffset+2i+1, for i in
// [0,ropeDim/2). All other rows are copied unchanged. A fresh [out, in] tensor is returned;
// the input is left untouched. ropeDim must be even.
func deinterleaveRoPE(w *tensor.Tensor, heads, block, peOffset, ropeDim int) *tensor.Tensor {
	out, in := w.Shape()[0], w.Shape()[1]
	res := tensor.New(tensor.F64, tensor.Shape{out, in})
	// Copy every row as-is first; the pe rows are then overwritten in permuted order.
	for r := range out {
		//perfscan:ignore PS1001 RoPE weight de-interleave copy at load, cold
		for c := range in {
			res.SetF64(w.AtF64(r, c), r, c)
		}
	}
	half := ropeDim / 2
	for h := range heads {
		base := h*block + peOffset
		for i := range half {
			src0 := base + 2*i      // interleaved even channel
			src1 := base + 2*i + 1  // interleaved odd channel
			dst0 := base + i        // split-half: first half
			dst1 := base + i + half // split-half: second half
			//perfscan:ignore PS1001 RoPE permute at load, cold
			for c := range in {
				res.SetF64(w.AtF64(src0, c), dst0, c)
				res.SetF64(w.AtF64(src1, c), dst1, c)
			}
		}
	}
	return res
}

type deepSeekQueryNames struct{ direct, down, norm, up string }

var deepSeekGGUFQueryNames = deepSeekQueryNames{
	direct: "attn_q.weight", down: "attn_q_a.weight", norm: "attn_q_a_norm.weight", up: "attn_q_b.weight",
}

func (names deepSeekQueryNames) validate(rank int, prefix string, exists func(string) bool) error {
	if rank > 0 && exists(prefix+names.direct) {
		return fmt.Errorf("nlp: DeepSeek-V2 direct query %s conflicts with q_lora_rank %d", prefix+names.direct, rank)
	}
	if rank == 0 {
		for _, name := range []string{names.down, names.norm, names.up} {
			if exists(prefix + name) {
				return fmt.Errorf("nlp: DeepSeek-V2 low-rank query tensor %s requires q_lora_rank", prefix+name)
			}
		}
	}
	return nil
}

func (b *DeepSeekV2Block) loadQuery(cfg DeepSeekV2Config, tensors map[string]*tensor.Tensor, prefix string, names deepSeekQueryNames) error {
	if err := names.validate(cfg.QLoraRank, prefix, func(name string) bool { _, ok := tensors[name]; return ok }); err != nil {
		return err
	}
	name, width := names.direct, cfg.Dim
	if cfg.QLoraRank > 0 {
		name, width = names.up, cfg.QLoraRank
		down, norm := tensors[prefix+names.down], tensors[prefix+names.norm]
		if down == nil || down.Ndim() != 2 || down.Shape()[0] != width || down.Shape()[1] != cfg.Dim {
			return fmt.Errorf("nlp: DeepSeek-V2 %s must have shape [%d,%d]", prefix+names.down, width, cfg.Dim)
		}
		if norm == nil || norm.Ndim() != 1 || norm.Numel() != width {
			return fmt.Errorf("nlp: DeepSeek-V2 %s must have length %d", prefix+names.norm, width)
		}
		b.WqA = transpose2D(down)
		b.QANorm = rmsFromGGUF(norm, cfg.Eps)
	}
	weight := tensors[prefix+name]
	qkHead := cfg.QKNope + cfg.QKRope
	if weight == nil || weight.Ndim() != 2 || weight.Shape()[0] != cfg.Heads*qkHead || weight.Shape()[1] != width {
		return fmt.Errorf("nlp: DeepSeek-V2 %s must have shape [%d,%d]", prefix+name, cfg.Heads*qkHead, width)
	}
	permuted, err := deinterleaveRoPEChecked(prefix+name, weight, cfg.Heads, qkHead, cfg.QKNope, cfg.QKRope)
	if err != nil {
		return err
	}
	if cfg.QLoraRank == 0 {
		b.Wq = transpose2D(permuted)
	} else {
		b.WqB = transpose2D(permuted)
	}
	return nil
}
