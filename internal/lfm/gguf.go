// Package lfm defines the encoded weights of Liquid text decoders.
package lfm

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type Config struct {
	Dim, Context, Vocab, Heads, KVHeads, HeadDim, Hidden, Taps int
	Eps, RopeBase, LocalRopeBase                               float64
	RopeFactors                                                []float32
	Experts, ExpertHidden, TopK, DenseLayers                   int
	ExpertGating                                               int
	ExpertScale                                                float64
}

type Model struct {
	Config    Config
	Embedding gguf.QuantTensor
	Norm      *nn.RMSNorm
	Output    *nn.QuantLinear
	Layers    []Layer
}

type Layer struct {
	OperatorNorm, FFNNorm         *nn.RMSNorm
	PostOperatorNorm, PostFFNNorm *nn.RMSNorm
	Attention                     *Attention
	Conv                          *ShortConv
	FFN                           *nn.QuantSwiGLU
	ExpertBias                    []float32
	ExpertRouter                  *tensor.Tensor
}

type Attention struct {
	Q, K, V, Out, Gate  *nn.QuantLinear
	Window              int
	QNorm, KNorm        *nn.RMSNorm
	QBias, KBias, VBias *tensor.Tensor
}

type ShortConv struct {
	In, Out *nn.QuantLinear
	Filter  []float32 // [channel, tap], oldest tap first
}

// Load reads causal LFM2, LFM2 MoE and LFM3 text checkpoints. Keep the GGUF open while
// any of the weights or embedding rows are still in use.
func Load(raw *gguf.RawFileHandle) (*Model, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("lfm: missing GGUF checkpoint")
	}
	arch, _ := raw.Metadata["general.architecture"].(string)
	if arch != "lfm2" && arch != "lfm2moe" && arch != "lfm3" {
		return nil, fmt.Errorf("lfm: checkpoint architecture is %q", arch)
	}
	meta := raw.Metadata
	key := func(suffix string) string { return arch + "." + suffix }
	if meta[key("attention.causal")] == false || number(meta[key("decision.block_count")]) > 0 {
		return nil, fmt.Errorf("lfm: expected a causal text checkpoint")
	}
	c := Config{
		Dim: number(meta[key("embedding_length")]), Context: number(meta[key("context_length")]),
		Heads: number(meta[key("attention.head_count")]), Hidden: number(meta[key("feed_forward_length")]),
		Taps: number(meta[key("shortconv.l_cache")]), Eps: decimal(meta[key("attention.layer_norm_rms_epsilon")]),
		RopeBase: decimal(meta[key("rope.freq_base")]), LocalRopeBase: decimal(meta[key("rope.freq_base_swa")]),
	}
	window := 0
	if value, present := meta[key("attention.sliding_window")]; present {
		window = number(value)
	}
	if _, present := meta[key("rope.freq_base")]; !present {
		c.RopeBase = 10000
	}
	count := number(meta[key("block_count")])
	if c.Dim < 1 || c.Dim > math.MaxInt32/3 || c.Heads < 1 || c.Hidden < 1 || c.Taps < 2 ||
		c.Context < 1 || window < 0 || count < 1 || count > len(raw.Tensors) ||
		c.Eps <= 0 || !finite(c.Eps) || c.RopeBase <= 0 || !finite(c.RopeBase) {
		return nil, fmt.Errorf("lfm: invalid model geometry or normalization and RoPE parameters")
	}
	c.DenseLayers = count
	if arch == "lfm2moe" {
		c.Experts = number(meta[key("expert_count")])
		c.ExpertHidden = number(meta[key("expert_feed_forward_length")])
		c.TopK = number(meta[key("expert_used_count")])
		c.ExpertGating = number(meta[key("expert_gating_func")])
		c.DenseLayers = number(meta[key("leading_dense_block_count")])
		c.ExpertScale = decimal(meta[key("expert_weights_scale")])
		if c.ExpertScale == 0 {
			c.ExpertScale = 1
		}
		if c.Experts <= 0 || c.TopK <= 0 || c.TopK > c.Experts || c.ExpertHidden <= 0 ||
			c.DenseLayers < 0 || c.DenseLayers >= count || c.ExpertScale <= 0 || c.ExpertScale > math.MaxFloat32 ||
			!finite(c.ExpertScale) || (c.ExpertGating != 1 && c.ExpertGating != 2) {
			return nil, fmt.Errorf("lfm: invalid Mixture-of-Experts geometry or routing")
		}
	}
	if value, present := meta[key("attention.key_length")]; present {
		c.HeadDim = number(value)
	} else if c.Dim%c.Heads == 0 {
		c.HeadDim = c.Dim / c.Heads
	}
	if c.HeadDim < 2 || c.HeadDim%2 != 0 || c.HeadDim > math.MaxInt32/c.Heads {
		return nil, fmt.Errorf("lfm: invalid rotary head width %d", c.HeadDim)
	}
	for _, suffix := range []string{"attention.value_length", "rope.dimension_count"} {
		if value, ok := meta[key(suffix)]; ok && number(value) != c.HeadDim {
			return nil, fmt.Errorf("lfm: unsupported %s %v for head width %d", key(suffix), value, c.HeadDim)
		}
	}
	kv, err := kvHeads(meta[key("attention.head_count_kv")], count, c.Heads)
	if err != nil {
		return nil, err
	}
	windows, err := attentionWindows(meta[key("attention.sliding_window_pattern")], window, kv, arch == "lfm3")
	if err != nil {
		return nil, err
	}
	if arch == "lfm3" && (c.LocalRopeBase <= 0 || !finite(c.LocalRopeBase)) {
		return nil, fmt.Errorf("lfm: LFM3 requires a valid local RoPE base")
	}
	for _, heads := range kv {
		if heads != 0 {
			c.KVHeads = heads
			break
		}
	}
	if c.KVHeads == 0 {
		return nil, fmt.Errorf("lfm: checkpoint has no attention layers")
	}
	embedding := raw.Tensors["token_embd.weight"]
	if len(embedding.Shape) != 2 || embedding.Shape[0] < 1 || embedding.Shape[1] != c.Dim {
		return nil, fmt.Errorf("lfm: invalid token embedding shape %v", embedding.Shape)
	}
	if err := embedding.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("lfm: token embedding: %w", err)
	}
	c.Vocab = embedding.Shape[0]
	w := ggufWeights{raw: raw}
	if _, present := raw.Tensors["rope_freqs.weight"]; present {
		c.RopeFactors = w.floats("rope_freqs.weight", c.HeadDim/2)
		for _, factor := range c.RopeFactors {
			if factor <= 0 || !finite(float64(factor)) {
				return nil, fmt.Errorf("lfm: invalid rotary frequency factor %v", factor)
			}
		}
	}
	m := &Model{Config: c, Embedding: embedding, Layers: make([]Layer, count)}
	norm := "token_embd_norm.weight"
	if arch == "lfm3" {
		norm = "output_norm.weight"
	}
	m.Norm = w.norm(norm, c.Dim, c.Eps)
	out := "output.weight"
	if _, ok := raw.Tensors[out]; !ok {
		out = "token_embd.weight"
	}
	m.Output = w.matrix(out, c.Vocab, c.Dim)
	for i, heads := range kv {
		prefix := fmt.Sprintf("blk.%d.", i)
		layer := &m.Layers[i]
		layer.OperatorNorm = w.norm(prefix+"attn_norm.weight", c.Dim, c.Eps)
		layer.FFNNorm = w.norm(prefix+"ffn_norm.weight", c.Dim, c.Eps)
		if arch == "lfm3" {
			layer.PostOperatorNorm = w.optionalNorm(prefix+"post_attention_norm.weight", c.Dim, c.Eps)
			layer.PostFFNNorm = w.optionalNorm(prefix+"post_ffw_norm.weight", c.Dim, c.Eps)
			if (layer.PostOperatorNorm == nil) != (layer.PostFFNNorm == nil) && w.err == nil {
				return nil, fmt.Errorf("lfm: LFM3 layer %d requires both post norms or neither", i)
			}
		}
		if i < c.DenseLayers {
			layer.FFN = &nn.QuantSwiGLU{
				Gate: w.matrix(prefix+"ffn_gate.weight", c.Hidden, c.Dim),
				Up:   w.matrix(prefix+"ffn_up.weight", c.Hidden, c.Dim),
				Down: w.matrix(prefix+"ffn_down.weight", c.Dim, c.Hidden),
			}
		} else {
			layer.ExpertBias = w.floats(prefix+"exp_probs_b.bias", c.Experts)
			router := w.floats(prefix+"ffn_gate_inp.weight", c.Experts, c.Dim)
			w.get(prefix+"ffn_gate_exps.weight", c.Experts, c.ExpertHidden, c.Dim)
			w.get(prefix+"ffn_up_exps.weight", c.Experts, c.ExpertHidden, c.Dim)
			w.get(prefix+"ffn_down_exps.weight", c.Experts, c.Dim, c.ExpertHidden)
			if w.err != nil {
				return nil, w.err
			}
			layer.ExpertRouter = tensor.New(tensor.F32, tensor.Shape{c.Dim, c.Experts})
			values := layer.ExpertRouter.Storage().F32()
			for expert := range c.Experts {
				for col := range c.Dim {
					values[col*c.Experts+expert] = router[expert*c.Dim+col]
				}
			}

			for _, bias := range layer.ExpertBias {
				if !finite(float64(bias)) {
					return nil, fmt.Errorf("lfm: %s has a nonfinite expert selection bias", prefix)
				}
			}
		}
		if heads == 0 {
			layer.Conv = &ShortConv{
				In:     w.matrix(prefix+"shortconv.in_proj.weight", 3*c.Dim, c.Dim),
				Out:    w.matrix(prefix+"shortconv.out_proj.weight", c.Dim, c.Dim),
				Filter: w.floats(prefix+"shortconv.conv.weight", c.Dim, c.Taps),
			}
		} else {
			width, queryWidth := heads*c.HeadDim, c.Heads*c.HeadDim
			layer.Attention = &Attention{
				Window: windows[i],
				Q:      w.matrix(prefix+"attn_q.weight", queryWidth, c.Dim),
				K:      w.matrix(prefix+"attn_k.weight", width, c.Dim),
				V:      w.matrix(prefix+"attn_v.weight", width, c.Dim),
				Out:    w.matrix(prefix+"attn_output.weight", c.Dim, queryWidth),
				QBias:  w.optionalBias(prefix+"attn_q.bias", queryWidth),
				KBias:  w.optionalBias(prefix+"attn_k.bias", width),
				VBias:  w.optionalBias(prefix+"attn_v.bias", width),
				QNorm:  w.norm(prefix+"attn_q_norm.weight", c.HeadDim, c.Eps),
				KNorm:  w.norm(prefix+"attn_k_norm.weight", c.HeadDim, c.Eps),
			}
			if arch == "lfm3" {
				layer.Attention.Gate = w.matrix(prefix+"attn_gate.weight", c.Heads, c.Dim)
			}
		}
		if w.err != nil {
			return nil, w.err
		}
	}
	return m, nil
}

// Close releases resident or converted inference weights allocated by callers.
func (m *Model) Close() error {
	var err error
	for _, layer := range m.Layers {
		if a := layer.Attention; a != nil {
			err = errors.Join(err, a.Q.Close(), a.K.Close(), a.V.Close(), a.Out.Close())
			if a.Gate != nil {
				err = errors.Join(err, a.Gate.Close())
			}
		} else {
			err = errors.Join(err, layer.Conv.In.Close(), layer.Conv.Out.Close())
		}
		if layer.FFN != nil {
			err = errors.Join(err, layer.FFN.Close())
		}
	}
	return errors.Join(err, m.Output.Close())
}

type ggufWeights struct {
	raw *gguf.RawFileHandle
	err error
}

func (w *ggufWeights) get(name string, shape ...int) gguf.QuantTensor {
	weight := w.raw.Tensors[name]
	if w.err == nil && !slices.Equal(weight.Shape, shape) {
		w.err = fmt.Errorf("lfm: %s has shape %v, want %v", name, weight.Shape, tensor.Shape(shape))
	}
	return weight
}

func (w *ggufWeights) matrix(name string, rows, cols int) *nn.QuantLinear {
	q := w.get(name, rows, cols)
	if w.err != nil {
		return nil
	}
	if pages, offset, ok := w.raw.MappedTensorPages(name); ok {
		linear, err := nn.NewMappedQuantLinear(q, pages, offset)
		if err != nil {
			w.err = fmt.Errorf("lfm: %s: %w", name, err)
		}
		return linear
	}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		w.err = fmt.Errorf("lfm: %s: %w", name, err)
		return nil
	}
	return &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: cols, Out: rows}
}

func (w *ggufWeights) floats(name string, shape ...int) []float32 {
	q := w.get(name, shape...)
	if w.err != nil {
		return nil
	}
	t, err := q.Dequantize()
	if err != nil {
		w.err = fmt.Errorf("lfm: %s: %w", name, err)
		return nil
	}
	return t.Storage().F32()
}

func (w *ggufWeights) optionalBias(name string, width int) *tensor.Tensor {
	if _, ok := w.raw.Tensors[name]; !ok {
		return nil
	}
	data := w.floats(name, width)
	if w.err != nil {
		return nil
	}
	return tensor.WrapFloat32(tensor.Shape{width}, data)
}

func (w *ggufWeights) norm(name string, width int, eps float64) *nn.RMSNorm {
	data := w.floats(name, width)
	if w.err != nil {
		return nil
	}
	return &nn.RMSNorm{Gamma: tensor.WrapFloat32(tensor.Shape{width}, data), Eps: eps}
}

func (w *ggufWeights) optionalNorm(name string, width int, eps float64) *nn.RMSNorm {
	if _, ok := w.raw.Tensors[name]; !ok {
		return nil
	}
	return w.norm(name, width, eps)
}

func attentionWindows(value any, width int, heads []int, mixed bool) ([]int, error) {
	out := make([]int, len(heads))
	if !mixed {
		for i, h := range heads {
			if h > 0 {
				out[i] = width
			}
		}
		return out, nil
	}
	pattern, ok := value.([]any)
	if !ok || len(pattern) != len(heads) || width < 1 {
		return nil, fmt.Errorf("lfm: LFM3 requires a sliding window and a per-layer attention pattern")
	}
	var sliding bool
	for i, v := range pattern {
		local, ok := v.(bool)
		if !ok || (local && heads[i] == 0) {
			return nil, fmt.Errorf("lfm: invalid LFM3 sliding window pattern at layer %d", i)
		}
		if local {
			out[i], sliding = width, true
		}
	}
	if !sliding {
		return nil, fmt.Errorf("lfm: LFM3 requires at least one sliding-window attention layer")
	}
	return out, nil
}

// RotaryFrequencies returns the split-half inverse frequencies for the
// global or local attention layers.
func (c Config) RotaryFrequencies(local bool) []float64 {
	base, factors := c.RopeBase, c.RopeFactors
	if local && c.LocalRopeBase > 0 {
		base, factors = c.LocalRopeBase, nil
	}
	frequencies := make([]float64, c.HeadDim/2)
	for i := range frequencies {
		frequencies[i] = math.Pow(base, -2*float64(i)/float64(c.HeadDim))
		if len(factors) != 0 {
			frequencies[i] /= float64(factors[i])
		}
	}
	return frequencies
}

func kvHeads(value any, layers, heads int) ([]int, error) {
	n := number(value)
	list, ok := value.([]any)
	if ok && len(list) != layers {
		return nil, fmt.Errorf("lfm: expected %d per-layer KV head counts, got %d", layers, len(list))
	}
	out := make([]int, layers)
	var shared int
	for i := range out {
		if ok {
			n = number(list[i])
		}
		if n < 0 || n > heads || (n > 0 && heads%n != 0) || (n > 0 && shared != 0 && n != shared) {
			return nil, fmt.Errorf("lfm: unsupported KV head count %d at layer %d", n, i)
		}
		out[i] = n
		if n > 0 {
			shared = n
		}
	}
	return out, nil
}

func number(value any) int {
	switch v := value.(type) {
	case uint32:
		if uint64(v) <= math.MaxInt32 {
			return int(v)
		}
	case int32:
		if v >= 0 {
			return int(v)
		}
	case uint16:
		return int(v)
	case uint64:
		if v <= math.MaxInt32 {
			return int(v)
		}
	}
	return -1
}

func decimal(value any) float64 {
	switch v := value.(type) {
	case float32:
		return float64(v)
	case float64:
		return v
	}
	return 0
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }
