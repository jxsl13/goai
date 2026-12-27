package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

const (
	ggufFullAttnInterval    = "full_attention_interval"
	ggufAttnRecurrentLayers = "attention.recurrent_layers"
	ggmlFloat32             = 0
)

// QuantQwen35FromGGUF builds a [QuantQwen35] from the metadata and
// still-quantized tensors of a GGUF file whose general.architecture is
// "qwen35" or "qwen35moe" (dense and routed Qwen3.5-family models).
//
// It follows llama.cpp's reading of the format: layer l is recurrent unless
// (l+1) is a multiple of full_attention_interval (default 4); norm gains are
// stored with Qwen's +1 offset already applied; ssm_a holds -exp(A_log).
// GGUF block_count includes the trailing nextn_predict_layers blocks. They
// are excluded from the decoder stack and its recurrent layer pattern.
// Keep the tensors' storage alive while using the model.
func QuantQwen35FromGGUF(meta map[string]any, tensors map[string]gguf.QuantTensor) (*QuantQwen35, error) {
	arch, _ := meta[ggufArch].(string)
	if arch != "qwen35" && arch != "qwen35moe" {
		return nil, fmt.Errorf("nlp: GGUF general.architecture=%q, want qwen35 or qwen35moe", arch)
	}
	g, err := qwen35GGUFGeometry(meta, arch, arch == "qwen35moe")
	if err != nil {
		return nil, err
	}
	c, moeCfg, sharedHidden, draftLayers := g.Qwen35Config, g.moe, g.sharedHidden, g.draftLayers

	t := qwen35Tensors{tensors: tensors}
	tok, err := t.get("token_embd.weight", 0, c.Dim)
	if err != nil {
		return nil, err
	}
	c.Vocab = tok.Shape[0]
	m := &QuantQwen35{Config: c, TokEmb: tok}
	if err := tok.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: qwen35 GGUF token_embd.weight rows cannot be gathered: %w", err)
	}
	if m.Norm, err = t.vec("output_norm.weight", c.Dim); err != nil {
		return nil, err
	}
	if _, ok := tensors["output.weight"]; ok {
		m.Out, err = t.linear("output.weight", c.Vocab, c.Dim)
	} else {
		m.Out, err = t.linear("token_embd.weight", c.Vocab, c.Dim)
	}
	if err != nil {
		return nil, err
	}

	for l := range c.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		layer, err := t.layer(p, c, moeCfg, sharedHidden, c.Recurrent[l])
		if err != nil {
			return nil, err
		}
		m.Layers = append(m.Layers, layer)
	}
	if draftLayers == 1 {
		p := fmt.Sprintf("blk.%d.", c.Layers)
		if _, present := tensors[p+"nextn.eh_proj.weight"]; present {
			m.mtp, m.mtpErr = t.mtp(p, m, moeCfg, sharedHidden)
		}
	}
	return m, nil
}

func (t qwen35Tensors) layer(p string, c Qwen35Config, moeCfg MixtralConfig, sharedHidden int, recurrent bool) (*QuantQwen35Layer, error) {
	var err error
	layer := &QuantQwen35Layer{}
	if layer.AttnNorm, err = t.vec(p+"attn_norm.weight", c.Dim); err != nil {
		return nil, err
	}
	if layer.PostNorm, err = t.vec(p+"post_attention_norm.weight", c.Dim); err != nil {
		return nil, err
	}
	return layer, t.block(layer, p, c, moeCfg, sharedHidden, recurrent)
}

// block loads the mixer and the feed-forward network of a layer.
func (t qwen35Tensors) block(layer *QuantQwen35Layer, p string, c Qwen35Config, moeCfg MixtralConfig, sharedHidden int, recurrent bool) (err error) {
	if moeCfg.Experts > 0 {
		if layer.MoE, err = quantMoEFromGGUF(moeCfg, t.tensors, p, true); err != nil {
			return err
		}
		if _, present := t.tensors[p+"ffn_up_shexp.weight"]; present || sharedHidden > 0 {
			width := sharedHidden
			if width == 0 {
				gate, err := t.get(p+"ffn_gate_shexp.weight", 0, c.Dim)
				if err != nil {
					return err
				}
				width = gate.Shape[0]
			}
			project := func(name string) (*nn.QuantLinear, error) {
				return t.linear(name, 0, 0)
			}
			if err := loadQuantSharedExpert(layer.MoE, p, c.Dim, width, t.tensors, project); err != nil {
				return err
			}
		}
	} else {
		layer.FFN = &nn.QuantSwiGLU{}
		if layer.FFN.Gate, err = t.linear(p+"ffn_gate.weight", c.Hidden, c.Dim); err != nil {
			return err
		}
		if layer.FFN.Up, err = t.linear(p+"ffn_up.weight", c.Hidden, c.Dim); err != nil {
			return err
		}
		if layer.FFN.Down, err = t.linear(p+"ffn_down.weight", c.Dim, c.Hidden); err != nil {
			return err
		}
	}
	if recurrent {
		layer.DeltaNet, err = t.deltaNet(p, c)
	} else {
		layer.Attn, err = t.attention(p, c)
	}
	return err
}

func (t qwen35Tensors) mtp(p string, trunk *QuantQwen35, moeCfg MixtralConfig, sharedHidden int) (*Qwen35MTP, error) {
	c := trunk.Config
	c.Layers, c.Recurrent = 1, []bool{false}
	layer, err := t.layer(p, c, moeCfg, sharedHidden, false)
	if err != nil {
		return nil, err
	}
	draft := &Qwen35MTP{Decoder: QuantQwen35{
		Config: c, TokEmb: trunk.TokEmb, Layers: []*QuantQwen35Layer{layer}, Norm: trunk.Norm, Out: trunk.Out,
	}}
	if draft.Merge, err = t.linear(p+"nextn.eh_proj.weight", c.Dim, 2*c.Dim); err != nil {
		return nil, err
	}
	if draft.EmbeddingNorm, err = t.vec(p+"nextn.enorm.weight", c.Dim); err != nil {
		return nil, err
	}
	if draft.HiddenNorm, err = t.vec(p+"nextn.hnorm.weight", c.Dim); err != nil {
		return nil, err
	}
	name := p + "nextn.embed_tokens.weight"
	if _, ok := t.tensors[name]; ok {
		if draft.Decoder.TokEmb, err = t.get(name, c.Vocab, c.Dim); err != nil {
			return nil, err
		}
		if err := draft.Decoder.TokEmb.GatherRowsF32(nil, nil); err != nil {
			return nil, fmt.Errorf("nlp: qwen35 GGUF %s rows cannot be gathered: %w", name, err)
		}
	}
	name = p + "nextn.shared_head_norm.weight"
	if _, ok := t.tensors[name]; ok {
		if draft.Decoder.Norm, err = t.vec(name, c.Dim); err != nil {
			return nil, err
		}
	}
	name = p + "nextn.shared_head_head.weight"
	if _, ok := t.tensors[name]; ok {
		if draft.Decoder.Out, err = t.linear(name, c.Vocab, c.Dim); err != nil {
			return nil, err
		}
	}
	return draft, nil
}

// qwen35Geometry is the shape of a hybrid decoder with its feed-forward and
// draft blocks.
type qwen35Geometry struct {
	Qwen35Config
	moe          MixtralConfig // Experts is zero in dense models
	sharedHidden int
	draftLayers  int // trailing MTP blocks, not counted in Layers
}

// qwen35GGUFGeometry reads and checks the metadata of arch.
func qwen35GGUFGeometry(meta map[string]any, arch string, routed bool) (g qwen35Geometry, err error) {
	c := &g.Qwen35Config
	key := func(suffix string) string { return arch + "." + suffix }
	ffnLength := ggufFFLen
	if routed {
		ffnLength = "expert_feed_forward_length"
	}
	for _, f := range []struct {
		dst *int
		key string
	}{
		{&c.Dim, ggufEmbLen}, {&c.Layers, ggufBlockCnt}, {&c.Hidden, ffnLength},
		{&c.Heads, ggufHeadCnt}, {&c.KVHeads, ggufHeadKV}, {&c.HeadDim, ggufKeyLen},
		{&c.RopeDim, ggufRopeDim}, {&c.ConvKernel, ggufSSMConvKernel},
		{&c.KeyHeads, ggufSSMGroupCount}, {&c.ValueHeads, ggufSSMDtRank}, {&c.StateDim, ggufSSMStateSize},
	} {
		v, err := metaInt(meta, key(f.key))
		if err != nil {
			return g, err
		}
		if v <= 0 {
			return g, fmt.Errorf("nlp: qwen35 GGUF %s must be positive, got %d", key(f.key), v)
		}
		*f.dst = v
	}
	if name := key("nextn_predict_layers"); meta[name] != nil {
		count, err := metaInt(meta, name)
		if err != nil {
			return g, err
		}
		if count < 0 || count >= c.Layers {
			return g, fmt.Errorf("nlp: GGUF %s %d exceeds decoder geometry (%d blocks)", name, count, c.Layers)
		}
		g.draftLayers = count
		c.Layers -= count
	}
	g.moe = MixtralConfig{Dim: c.Dim, Hidden: c.Hidden}
	if routed {
		var err error
		if g.moe.Experts, err = metaPositiveInt(meta, key(ggufExpertCnt)); err != nil {
			return g, err
		}
		if g.moe.TopK, err = metaPositiveInt(meta, key(ggufExpertUsed)); err != nil {
			return g, err
		}
		if g.moe.TopK > g.moe.Experts {
			return g, fmt.Errorf("nlp: GGUF %s %d exceeds expert count %d", key(ggufExpertUsed), g.moe.TopK, g.moe.Experts)
		}
		if meta[key("expert_shared_feed_forward_length")] != nil {
			g.sharedHidden, err = metaPositiveInt(meta, key("expert_shared_feed_forward_length"))
			if err != nil {
				return g, err
			}
		}
	}
	c.RopeBase = metaFloat(meta, key(ggufRopeFreq), 10000)
	c.Eps = float32(metaFloat(meta, key(ggufRMSEps), 1e-6))
	switch {
	case c.Heads%c.KVHeads != 0:
		return g, fmt.Errorf("nlp: qwen35 GGUF head_count %d is not a multiple of head_count_kv %d", c.Heads, c.KVHeads)
	case c.ValueHeads%c.KeyHeads != 0:
		return g, fmt.Errorf("nlp: qwen35 GGUF time_step_rank %d is not a multiple of group_count %d", c.ValueHeads, c.KeyHeads)
	case c.RopeDim%2 != 0 || c.RopeDim > c.HeadDim:
		return g, fmt.Errorf("nlp: qwen35 GGUF rope.dimension_count %d invalid for head width %d", c.RopeDim, c.HeadDim)
	case c.ConvKernel < 2:
		return g, fmt.Errorf("nlp: qwen35 GGUF ssm.conv_kernel %d must be at least 2", c.ConvKernel)
	}
	if inner, err := metaInt(meta, key(ggufSSMInnerSize)); err == nil && inner != c.valueDim() {
		return g, fmt.Errorf("nlp: qwen35 GGUF ssm.inner_size %d, want time_step_rank·state_size = %d", inner, c.valueDim())
	}
	rec, err := qwen35RecurrentLayers(meta, key, c.Layers)
	if err != nil {
		return g, err
	}
	c.Recurrent = rec
	return g, nil
}

// qwen35RecurrentLayers reads attention.recurrent_layers when present and
// otherwise derives the pattern from full_attention_interval.
func qwen35RecurrentLayers(meta map[string]any, key func(string) string, layers int) ([]bool, error) {
	rec := make([]bool, layers)
	if arr, ok := meta[key(ggufAttnRecurrentLayers)].([]any); ok && len(arr) >= layers {
		for l := range layers {
			switch v := arr[l].(type) {
			case bool:
				rec[l] = v
			case uint8:
				rec[l] = v != 0
			case int8:
				rec[l] = v != 0
			default:
				return nil, fmt.Errorf("nlp: qwen35 GGUF %s[%d] is %T", key(ggufAttnRecurrentLayers), l, arr[l])
			}
		}
		return rec, nil
	}
	interval := 4
	if v, err := metaInt(meta, key(ggufFullAttnInterval)); err == nil {
		if v <= 0 {
			return nil, fmt.Errorf("nlp: qwen35 GGUF %s must be positive, got %d", key(ggufFullAttnInterval), v)
		}
		interval = v
	}
	for l := range rec {
		rec[l] = (l+1)%interval != 0
	}
	return rec, nil
}

type qwen35Tensors struct{ tensors map[string]gguf.QuantTensor }

// get returns a 2-D tensor and checks its [rows, cols] shape; a zero
// dimension is not checked.
func (t qwen35Tensors) get(name string, rows, cols int) (gguf.QuantTensor, error) {
	qt, ok := t.tensors[name]
	if !ok {
		return qt, fmt.Errorf("nlp: GGUF missing %s", name)
	}
	if len(qt.Shape) != 2 || (rows > 0 && qt.Shape[0] != rows) || (cols > 0 && qt.Shape[1] != cols) {
		return qt, fmt.Errorf("nlp: qwen35 GGUF %s has shape %v, want [%d, %d]", name, qt.Shape, rows, cols)
	}
	return qt, nil
}

func (t qwen35Tensors) linear(name string, out, in int) (*nn.QuantLinear, error) {
	qt, err := t.get(name, out, in)
	if err != nil {
		return nil, err
	}
	if !quantMatMulSupported(qt.GGType) {
		return nil, fmt.Errorf("nlp: GGUF %s ggml type %d is not a quantized-matmul format", name, qt.GGType)
	}
	return &nn.QuantLinear{Weight: qt.Data, QT: gguf.QuantType(qt.GGType), In: qt.Shape[1], Out: qt.Shape[0]}, nil
}

// vec decodes a small tensor with n elements to f32.
func (t qwen35Tensors) vec(name string, n int) ([]float32, error) {
	qt, ok := t.tensors[name]
	if !ok {
		return nil, fmt.Errorf("nlp: GGUF missing %s", name)
	}
	v, err := qt.Dequantize()
	if err != nil {
		return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
	}
	if v.Numel() != n {
		return nil, fmt.Errorf("nlp: qwen35 GGUF %s has %d elements, want %d", name, v.Numel(), n)
	}
	return v.Contiguous().Storage().F32(), nil
}

func (t qwen35Tensors) attention(p string, c Qwen35Config) (*QuantQwen35Attention, error) {
	a := &QuantQwen35Attention{}
	var err error
	if a.Wq, err = t.linear(p+"attn_q.weight", 2*c.Heads*c.HeadDim, c.Dim); err != nil {
		return nil, err
	}
	if a.Wk, err = t.linear(p+"attn_k.weight", c.KVHeads*c.HeadDim, c.Dim); err != nil {
		return nil, err
	}
	if a.Wv, err = t.linear(p+"attn_v.weight", c.KVHeads*c.HeadDim, c.Dim); err != nil {
		return nil, err
	}
	if a.Wo, err = t.linear(p+"attn_output.weight", c.Dim, c.Heads*c.HeadDim); err != nil {
		return nil, err
	}
	if a.QNorm, err = t.vec(p+"attn_q_norm.weight", c.HeadDim); err != nil {
		return nil, err
	}
	if a.KNorm, err = t.vec(p+"attn_k_norm.weight", c.HeadDim); err != nil {
		return nil, err
	}
	return a, nil
}

func (t qwen35Tensors) deltaNet(p string, c Qwen35Config) (*QuantQwen35DeltaNet, error) {
	d := &QuantQwen35DeltaNet{}
	var err error
	if _, packed := t.tensors[p+"attn_qkv_gate.weight"]; packed {
		if d.QKVGate, err = t.linear(p+"attn_qkv_gate.weight", c.convDim()+c.valueDim(), c.Dim); err != nil {
			return nil, err
		}
	} else {
		if d.QKV, err = t.linear(p+"attn_qkv.weight", c.convDim(), c.Dim); err != nil {
			return nil, err
		}
		if d.Gate, err = t.linear(p+"attn_gate.weight", c.valueDim(), c.Dim); err != nil {
			return nil, err
		}
	}
	beta, alpha, packed := p+"ssm_beta.weight", p+"ssm_alpha.weight", p+"ssm_beta_alpha.weight"
	if w, present := t.tensors[packed]; present {
		if w.GGType == ggmlFloat32 {
			d.BetaAlphaF32, err = t.floatGatePair(c.Dim, 2*c.ValueHeads, packed)
		} else {
			d.BetaAlpha, err = t.linear(packed, 2*c.ValueHeads, c.Dim)
		}
		if err != nil {
			return nil, err
		}
	} else if t.isFloat32(beta) || t.isFloat32(alpha) {
		if d.BetaAlphaF32, err = t.floatGatePair(c.Dim, c.ValueHeads, beta, alpha); err != nil {
			return nil, err
		}
	} else {
		if d.Beta, err = t.linear(beta, c.ValueHeads, c.Dim); err != nil {
			return nil, err
		}
		if d.Alpha, err = t.linear(alpha, c.ValueHeads, c.Dim); err != nil {
			return nil, err
		}
	}
	if d.Out, err = t.linear(p+"ssm_out.weight", c.Dim, c.valueDim()); err != nil {
		return nil, err
	}
	if d.Conv, err = t.vec(p+"ssm_conv1d.weight", c.convDim()*c.ConvKernel); err != nil {
		return nil, err
	}
	if d.DtBias, err = t.vec(p+"ssm_dt.bias", c.ValueHeads); err != nil {
		return nil, err
	}
	if d.A, err = t.vec(p+"ssm_a", c.ValueHeads); err != nil {
		return nil, err
	}
	if d.Norm, err = t.vec(p+"ssm_norm.weight", c.StateDim); err != nil {
		return nil, err
	}
	return d, nil
}

func (t qwen35Tensors) isFloat32(name string) bool {
	w, ok := t.tensors[name]
	return ok && w.GGType == ggmlFloat32
}

func (t qwen35Tensors) floatGatePair(in, width int, names ...string) (*tensor.Tensor, error) {
	out := width * len(names)
	data := make([]float32, in*out)
	for slot, name := range names {
		w, err := t.get(name, width, in)
		if err != nil {
			return nil, err
		}
		m, err := w.Dequantize()
		if err != nil {
			return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
		}
		rows := m.Cast(tensor.F32).Contiguous().Storage().F32()
		for row := range width {
			for col, value := range rows[row*in : (row+1)*in] {
				data[col*out+slot*width+row] = value
			}
		}
	}
	return tensor.WrapFloat32(tensor.Shape{in, out}, data), nil
}
