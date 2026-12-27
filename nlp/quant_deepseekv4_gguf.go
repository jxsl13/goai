package nlp

import (
	"errors"
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
)

const (
	deepSeekV4Arch = "deepseek4"
	// The square root of softplus, llama.cpp's fourth gating function.
	deepSeekV4Gating = 4
)

// QuantDeepSeekV4FromGGUF loads a DeepSeek-V4 checkpoint (architecture
// "deepseek4"). The model borrows the weights, so keep raw open while using
// it. Draft layers in the file are ignored.
func QuantDeepSeekV4FromGGUF(raw *gguf.RawFileHandle) (*QuantDeepSeekV4, error) {
	t := deepSeekV4Tensors{qwen35Tensors{tensors: raw.Tensors}}
	c, err := deepSeekV4Geometry(raw.Metadata, t)
	if err != nil {
		return nil, err
	}
	m := &QuantDeepSeekV4{Config: c, raw: raw}
	if m.TokEmb, err = t.get("token_embd.weight", 0, c.Dim); err != nil {
		return nil, err
	}
	if err := m.TokEmb.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: deepseek4 GGUF token_embd.weight rows cannot be gathered: %w", err)
	}
	m.Config.Vocab = m.TokEmb.Shape[0]
	c = m.Config
	m.rates, _ = backend.RoPEFreqs(c.RopeDim, backend.RoPEAttrs{Base: c.RopeBase})
	m.compRates, _ = backend.RoPEFreqs(c.RopeDim, c.CompressRope)
	if m.Head, err = t.mix("output_hc_", c.Streams, 1, c); err != nil {
		return nil, err
	}
	if err := errors.Join(
		t.vecInto(&m.Norm, "output_norm.weight", c.Dim),
		t.dense(&m.Out, "output.weight", c.Vocab, c.Dim),
	); err != nil {
		return nil, err
	}
	for l := range c.Layers {
		layer, err := t.layer(l, c)
		if err != nil {
			return nil, err
		}
		m.Layers = append(m.Layers, layer)
	}
	return m, nil
}

func deepSeekV4Geometry(meta map[string]any, t deepSeekV4Tensors) (c DeepSeekV4Config, err error) {
	if arch, _ := meta[ggufArch].(string); arch != deepSeekV4Arch {
		return c, fmt.Errorf("nlp: GGUF general.architecture=%q, want %s", arch, deepSeekV4Arch)
	}
	key := func(suffix string) string { return deepSeekV4Arch + "." + suffix }
	var expertsShared, gating int
	for _, f := range []struct {
		dst *int
		key string
	}{
		{&c.Layers, ggufBlockCnt}, {&c.Dim, ggufEmbLen},
		{&c.Heads, ggufHeadCnt}, {&c.HeadDim, ggufKeyLen}, {&c.RopeDim, ggufRopeDim},
		{&c.QueryRank, "attention.q_lora_rank"}, {&c.Window, "attention.sliding_window"},
		{&c.OutputGroups, "attention.output_group_count"}, {&c.OutputRank, "attention.output_lora_rank"},
		{&c.IndexHeads, "attention.indexer.head_count"}, {&c.IndexDim, "attention.indexer.key_length"},
		{&c.IndexBlocks, "attention.indexer.top_k"},
		{&c.Streams, "hyper_connection.count"}, {&c.SinkhornSteps, "hyper_connection.sinkhorn_iterations"},
		{&c.Experts, ggufExpertCnt}, {&c.TopK, ggufExpertUsed}, {&c.Hidden, "expert_feed_forward_length"},
		{&expertsShared, "expert_shared_count"}, {&gating, "expert_gating_func"},
	} {
		if *f.dst, err = metaPositiveInt(meta, key(f.key)); err != nil {
			return c, err
		}
	}
	c.SharedHidden = expertsShared * c.Hidden
	if c.HashLayers, err = metaInt(meta, key("hash_layer_count")); err != nil {
		return c, err
	}
	if draft := meta[key("nextn_predict_layers")]; draft != nil {
		n, err := metaInt(meta, key("nextn_predict_layers"))
		if err != nil {
			return c, err
		}
		// Files without the draft weights count the decoder blocks only.
		if _, present := t.tensors[fmt.Sprintf("blk.%d.nextn.eh_proj.weight", c.Layers-n)]; present {
			c.Layers -= n
		}
	}
	c.Eps = float32(metaFloat(meta, key(ggufRMSEps), 0))
	c.StreamEps = float32(metaFloat(meta, key("hyper_connection.epsilon"), 0))
	c.ExpertScale = float32(metaFloat(meta, key("expert_weights_scale"), 0))
	c.NormalizeExperts = metaBool(meta, key("expert_weights_norm"), false)
	if !(c.Eps > 0) || !(c.StreamEps > 0) || !(c.ExpertScale > 0) {
		return c, fmt.Errorf("nlp: deepseek4 GGUF needs a positive %s, %s and %s",
			key(ggufRMSEps), key("hyper_connection.epsilon"), key("expert_weights_scale"))
	}
	if err := deepSeekV4Rope(meta, key, &c); err != nil {
		return c, err
	}
	if c.ExpertClamp, err = metaFloatVec(meta, key("swiglu_clamp_exp"), c.Layers); err != nil {
		return c, err
	}
	c.SharedClamp = c.ExpertClamp
	if name := key("swiglu_clamp_shexp"); meta[name] != nil {
		if c.SharedClamp, err = metaFloatVec(meta, name, c.Layers); err != nil {
			return c, err
		}
	}

	name := key("attention.compress_ratios")
	ratios, _ := meta[name].([]any)
	if len(ratios) < c.Layers {
		return c, fmt.Errorf("nlp: GGUF %s has %d entries for %d layers", name, len(ratios), c.Layers)
	}
	for _, v := range ratios[:c.Layers] {
		ratio, err := metaInt(map[string]any{name: v}, name)
		if err != nil {
			return c, err
		}
		if ratio != 0 && ratio != deepSeekV4SparseRatio && ratio != deepSeekV4HeavyRatio {
			return c, fmt.Errorf("nlp: GGUF %s contains %d, want 0, %d or %d", name, ratio, deepSeekV4SparseRatio, deepSeekV4HeavyRatio)
		}
		c.Ratios = append(c.Ratios, ratio)
	}

	switch groups, _ := metaInt(meta, key("expert_group_count")); {
	case gating != deepSeekV4Gating:
		return c, fmt.Errorf("nlp: GGUF %s=%d, want %d", key("expert_gating_func"), gating, deepSeekV4Gating)
	case groups > 1:
		return c, fmt.Errorf("nlp: deepseek4 GGUF has %d expert groups, which are not supported", groups)
	case c.TopK > c.Experts:
		return c, fmt.Errorf("nlp: deepseek4 GGUF selects %d of %d experts", c.TopK, c.Experts)
	case c.HashLayers < 0 || c.HashLayers > c.Layers:
		return c, fmt.Errorf("nlp: deepseek4 GGUF has %d hash-routed of %d layers", c.HashLayers, c.Layers)
	case c.Heads%c.OutputGroups != 0:
		return c, fmt.Errorf("nlp: deepseek4 GGUF splits %d heads into %d output groups", c.Heads, c.OutputGroups)
	case c.RopeDim%2 != 0 || c.RopeDim > min(c.HeadDim, c.IndexDim):
		return c, fmt.Errorf("nlp: deepseek4 GGUF rotates %d of %d key and %d indexer channels", c.RopeDim, c.HeadDim, c.IndexDim)
	}
	return c, nil
}

// deepSeekV4Rope reads the rotary settings. Context extension applies only to
// layers with compressed blocks, because the others read a short window.
func deepSeekV4Rope(meta map[string]any, key func(string) string, c *DeepSeekV4Config) error {
	c.RopeBase = metaFloat(meta, key(ggufRopeFreq), 10000)
	c.CompressRope.Base = metaFloat(meta, key("attention.compress_rope_freq_base"), 0)
	if !(c.RopeBase > 0) || !(c.CompressRope.Base > 0) {
		return fmt.Errorf("nlp: deepseek4 GGUF needs positive rotary bases, got %v and %v", c.RopeBase, c.CompressRope.Base)
	}
	kind, _ := meta[key("rope.scaling.type")].(string)
	switch kind {
	case "", "none":
		return nil
	case "yarn":
	default:
		return fmt.Errorf("nlp: deepseek4 GGUF has rope scaling %q, want yarn or none", kind)
	}
	context, err := metaPositiveInt(meta, key("rope.scaling.original_context_length"))
	if err != nil {
		return err
	}
	c.CompressRope.YaRNScale = metaFloat(meta, key("rope.scaling.factor"), 1)
	c.CompressRope.YaRNOrigCtx = float64(context)
	c.CompressRope.YaRNBetaFast = metaFloat(meta, key("rope.scaling.yarn_beta_fast"), 32)
	c.CompressRope.YaRNBetaSlow = metaFloat(meta, key("rope.scaling.yarn_beta_slow"), 1)
	if !(c.CompressRope.YaRNScale >= 1) {
		return fmt.Errorf("nlp: deepseek4 GGUF has rope scaling factor %v, want at least 1", c.CompressRope.YaRNScale)
	}
	return nil
}

// metaFloatVec reads one value per layer from an array or a single number.
func metaFloatVec(meta map[string]any, key string, layers int) ([]float32, error) {
	values, isArray := meta[key].([]any)
	if isArray && len(values) < layers {
		return nil, fmt.Errorf("nlp: GGUF %s has %d entries for %d layers", key, len(values), layers)
	}
	out := make([]float32, layers)
	for l := range out {
		v := meta[key]
		if isArray {
			v = values[l]
		}
		f, ok := v.(float32)
		if !ok {
			return nil, fmt.Errorf("nlp: GGUF %s is %T, want float32", key, v)
		}
		out[l] = f
	}
	return out, nil
}

// deepSeekV4Tensors looks up tensors. Unlike the Qwen loaders it also accepts
// unquantized matrices, because the hyper-connections are stored as F32.
type deepSeekV4Tensors struct{ qwen35Tensors }

func (t deepSeekV4Tensors) dense(dst **nn.QuantLinear, name string, out, in int) error {
	w, err := t.get(name, out, in)
	if err != nil {
		return err
	}
	if !llamaProjectionSupported(w.GGType) {
		return fmt.Errorf("nlp: GGUF %s ggml type %d is not a matmul format", name, w.GGType)
	}
	*dst = &nn.QuantLinear{Weight: w.Data, QT: gguf.QuantType(w.GGType), In: in, Out: out}
	return nil
}

func (t deepSeekV4Tensors) mix(p string, out, parts int, c DeepSeekV4Config) (*DeepSeekV4HyperConnection, error) {
	w := &DeepSeekV4HyperConnection{}
	return w, errors.Join(
		t.dense(&w.Weights, p+"fn.weight", out, c.Streams*c.Dim),
		t.vecInto(&w.Scale, p+"scale.weight", parts),
		t.vecInto(&w.Base, p+"base.weight", out),
	)
}

func (t deepSeekV4Tensors) layer(l int, c DeepSeekV4Config) (*QuantDeepSeekV4Layer, error) {
	p := fmt.Sprintf("blk.%d.", l)
	layer := &QuantDeepSeekV4Layer{}
	var err [5]error
	layer.AttnMix, err[0] = t.mix(p+"hc_attn_", (2+c.Streams)*c.Streams, 3, c)
	layer.FFNMix, err[1] = t.mix(p+"hc_ffn_", (2+c.Streams)*c.Streams, 3, c)
	layer.Attn, err[2] = t.attention(p, c.Ratios[l], c)
	layer.MoE, err[3] = t.experts(p, l < c.HashLayers, c)
	err[4] = errors.Join(
		t.vecInto(&layer.AttnNorm, p+"attn_norm.weight", c.Dim),
		t.vecInto(&layer.FFNNorm, p+"ffn_norm.weight", c.Dim),
	)
	return layer, errors.Join(err[:]...)
}

func (t deepSeekV4Tensors) attention(p string, ratio int, c DeepSeekV4Config) (*QuantDeepSeekV4Attention, error) {
	a := &QuantDeepSeekV4Attention{}
	if err := errors.Join(
		t.dense(&a.QA, p+"attn_q_a.weight", c.QueryRank, c.Dim),
		t.vecInto(&a.QNorm, p+"attn_q_a_norm.weight", c.QueryRank),
		t.dense(&a.QB, p+"attn_q_b.weight", c.Heads*c.HeadDim, c.QueryRank),
		t.dense(&a.KV, p+"attn_kv.weight", c.HeadDim, c.Dim),
		t.vecInto(&a.KVNorm, p+"attn_kv_a_norm.weight", c.HeadDim),
		t.vecInto(&a.Sinks, p+"attn_sinks.weight", c.Heads),
		t.dense(&a.OB, p+"attn_output_b.weight", c.Dim, c.OutputGroups*c.OutputRank),
	); err != nil {
		return nil, err
	}
	// The factors of all groups are stacked in one matrix.
	name, width := p+"attn_output_a.weight", c.Heads/c.OutputGroups*c.HeadDim
	var stack *nn.QuantLinear
	if err := t.dense(&stack, name, c.OutputGroups*c.OutputRank, width); err != nil {
		return nil, err
	}
	size := len(stack.Weight) / c.OutputGroups
	for g := range c.OutputGroups {
		a.OA = append(a.OA, &nn.QuantLinear{Weight: stack.Weight[g*size:][:size:size], QT: stack.QT, In: width, Out: c.OutputRank})
	}
	if ratio == 0 {
		return a, nil
	}
	var err error
	if a.Blocks, err = t.compressor(p+"attn_compressor_", ratio, c.HeadDim, c); err != nil || ratio != deepSeekV4SparseRatio {
		return a, err
	}
	if a.Index, err = t.compressor(p+"indexer_compressor_", ratio, c.IndexDim, c); err != nil {
		return nil, err
	}
	return a, errors.Join(
		t.dense(&a.IndexQ, p+"indexer.attn_q_b.weight", c.IndexHeads*c.IndexDim, c.QueryRank),
		t.dense(&a.IndexHeadScale, p+"indexer.proj.weight", c.IndexHeads, c.Dim),
	)
}

func (t deepSeekV4Tensors) compressor(p string, ratio, dim int, c DeepSeekV4Config) (*QuantDeepSeekV4Compressor, error) {
	width := dim
	if ratio == deepSeekV4SparseRatio {
		width = 2 * dim // blocks overlap
	}
	w := &QuantDeepSeekV4Compressor{}
	return w, errors.Join(
		t.dense(&w.KV, p+"kv.weight", width, c.Dim),
		t.dense(&w.Gate, p+"gate.weight", width, c.Dim),
		t.vecInto(&w.Position, p+"ape.weight", ratio*width),
		t.vecInto(&w.Norm, p+"norm.weight", dim),
	)
}

func (t deepSeekV4Tensors) experts(p string, hashed bool, c DeepSeekV4Config) (*QuantDeepSeekV4MoE, error) {
	moe := &QuantDeepSeekV4MoE{Shared: &nn.QuantSwiGLU{}}
	if err := errors.Join(
		t.dense(&moe.Router, p+"ffn_gate_inp.weight", c.Experts, c.Dim),
		t.dense(&moe.Shared.Gate, p+"ffn_gate_shexp.weight", c.SharedHidden, c.Dim),
		t.dense(&moe.Shared.Up, p+"ffn_up_shexp.weight", c.SharedHidden, c.Dim),
		t.dense(&moe.Shared.Down, p+"ffn_down_shexp.weight", c.Dim, c.SharedHidden),
	); err != nil {
		return nil, err
	}
	var banks [3]gguf.QuantTensor
	for i, name := range expertWeightNames {
		bank, present := t.tensors[p+name]
		if !present {
			return nil, fmt.Errorf("nlp: GGUF missing %s%s", p, name)
		}
		if !llamaProjectionSupported(bank.GGType) {
			return nil, fmt.Errorf("nlp: GGUF %s%s ggml type %d is not a matmul format", p, name, bank.GGType)
		}
		banks[i] = bank
	}
	var err error
	if moe.Experts, err = loadFusedExperts(p, banks, c.Dim, c.Hidden, true); err != nil {
		return nil, err
	}
	if len(moe.Experts) != c.Experts {
		return nil, fmt.Errorf("nlp: deepseek4 GGUF %s has %d experts, want %d", p, len(moe.Experts), c.Experts)
	}
	if !hashed {
		return moe, t.vecInto(&moe.Bias, p+"exp_probs_b.bias", c.Experts)
	}
	name := p + "ffn_gate_tid2eid.weight"
	table, err := t.get(name, c.Vocab, c.TopK)
	if err != nil {
		return nil, err
	}
	if table.GGType != uint32(gguf.I32) {
		return nil, fmt.Errorf("nlp: GGUF %s has ggml type %d, want I32", name, table.GGType)
	}
	routes, err := table.Dequantize()
	if err != nil {
		return nil, fmt.Errorf("nlp: GGUF %s: %w", name, err)
	}
	for i, v := range routes.Storage().F32() {
		if v < 0 || int(v) >= c.Experts {
			return nil, fmt.Errorf("nlp: GGUF %s routes token %d to expert %v of %d", name, i/c.TopK, v, c.Experts)
		}
		moe.Routes = append(moe.Routes, int32(v))
	}
	return moe, nil
}
