// Package lfm2 defines the encoded weights of Liquid LFM2 text decoders.
package lfm2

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
	Dim, Context, Vocab, Heads, KVHeads, HeadDim, Hidden, Taps, Window int
	Eps, RopeBase                                                      float64
}

type Model struct {
	Config    Config
	Embedding gguf.QuantTensor
	Norm      *nn.RMSNorm
	Output    *nn.QuantLinear
	Layers    []Layer
}

type Layer struct {
	OperatorNorm, FFNNorm *nn.RMSNorm
	Attention             *Attention
	Conv                  *ShortConv
	FFN                   *nn.QuantSwiGLU
}

type Attention struct {
	Q, K, V, Out        *nn.QuantLinear
	QNorm, KNorm        *nn.RMSNorm
	QBias, KBias, VBias *tensor.Tensor
}

type ShortConv struct {
	In, Out *nn.QuantLinear
	Filter  []float32 // [channel, tap], oldest tap first
}

// Load reads causal, dense LFM2 text checkpoints. Keep the GGUF open while
// any of the weights or embedding rows are still in use.
func Load(raw *gguf.RawFileHandle) (*Model, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("lfm2: missing GGUF checkpoint")
	}
	if raw.Metadata["general.architecture"] != "lfm2" {
		return nil, fmt.Errorf("lfm2: checkpoint architecture is %v", raw.Metadata["general.architecture"])
	}
	if raw.Metadata["lfm2.attention.causal"] == false || number(raw.Metadata["lfm2.decision.block_count"]) > 0 {
		return nil, fmt.Errorf("lfm2: expected a causal text checkpoint")
	}
	meta := raw.Metadata
	c := Config{
		Dim: number(meta["lfm2.embedding_length"]), Context: number(meta["lfm2.context_length"]),
		Heads: number(meta["lfm2.attention.head_count"]), Hidden: number(meta["lfm2.feed_forward_length"]),
		Taps: number(meta["lfm2.shortconv.l_cache"]), Window: number(meta["lfm2.attention.sliding_window"]),
		Eps: decimal(meta["lfm2.attention.layer_norm_rms_epsilon"]), RopeBase: decimal(meta["lfm2.rope.freq_base"]),
	}
	if _, present := meta["lfm2.attention.sliding_window"]; !present {
		c.Window = 0
	}
	if _, present := meta["lfm2.rope.freq_base"]; !present {
		c.RopeBase = 10000
	}
	count := number(meta["lfm2.block_count"])
	if c.Dim < 1 || c.Dim > math.MaxInt32/3 || c.Heads < 1 || c.Dim%c.Heads != 0 ||
		c.Hidden < 1 || c.Taps < 2 || c.Context < 1 || c.Window < 0 || count < 1 || count > len(raw.Tensors) ||
		c.Eps <= 0 || !finite(c.Eps) || c.RopeBase <= 0 || !finite(c.RopeBase) {
		return nil, fmt.Errorf("lfm2: invalid model geometry or normalization and RoPE parameters")
	}
	c.HeadDim = c.Dim / c.Heads
	if c.HeadDim%2 != 0 {
		return nil, fmt.Errorf("lfm2: rotary head width %d must be even", c.HeadDim)
	}
	for _, key := range []string{"lfm2.attention.key_length", "lfm2.attention.value_length", "lfm2.rope.dimension_count"} {
		if value, ok := meta[key]; ok && number(value) != c.HeadDim {
			return nil, fmt.Errorf("lfm2: unsupported %s %v for head width %d", key, value, c.HeadDim)
		}
	}
	kv, err := kvHeads(meta["lfm2.attention.head_count_kv"], count, c.Heads)
	if err != nil {
		return nil, err
	}
	for _, heads := range kv {
		if heads != 0 {
			c.KVHeads = heads
			break
		}
	}
	if c.KVHeads == 0 {
		return nil, fmt.Errorf("lfm2: checkpoint has no attention layers")
	}
	embedding := raw.Tensors["token_embd.weight"]
	if len(embedding.Shape) != 2 || embedding.Shape[0] < 1 || embedding.Shape[1] != c.Dim {
		return nil, fmt.Errorf("lfm2: invalid token embedding shape %v", embedding.Shape)
	}
	if err := embedding.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("lfm2: token embedding: %w", err)
	}
	c.Vocab = embedding.Shape[0]
	w := ggufWeights{raw: raw}
	m := &Model{Config: c, Embedding: embedding, Layers: make([]Layer, count)}
	m.Norm = w.norm("token_embd_norm.weight", c.Dim, c.Eps)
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
		layer.FFN = &nn.QuantSwiGLU{
			Gate: w.matrix(prefix+"ffn_gate.weight", c.Hidden, c.Dim),
			Up:   w.matrix(prefix+"ffn_up.weight", c.Hidden, c.Dim),
			Down: w.matrix(prefix+"ffn_down.weight", c.Dim, c.Hidden),
		}
		if heads == 0 {
			layer.Conv = &ShortConv{
				In:     w.matrix(prefix+"shortconv.in_proj.weight", 3*c.Dim, c.Dim),
				Out:    w.matrix(prefix+"shortconv.out_proj.weight", c.Dim, c.Dim),
				Filter: w.floats(prefix+"shortconv.conv.weight", c.Dim, c.Taps),
			}
		} else {
			width := heads * c.HeadDim
			layer.Attention = &Attention{
				Q:     w.matrix(prefix+"attn_q.weight", c.Dim, c.Dim),
				K:     w.matrix(prefix+"attn_k.weight", width, c.Dim),
				V:     w.matrix(prefix+"attn_v.weight", width, c.Dim),
				Out:   w.matrix(prefix+"attn_output.weight", c.Dim, c.Dim),
				QBias: w.optionalBias(prefix+"attn_q.bias", c.Dim),
				KBias: w.optionalBias(prefix+"attn_k.bias", width),
				VBias: w.optionalBias(prefix+"attn_v.bias", width),
				QNorm: w.norm(prefix+"attn_q_norm.weight", c.HeadDim, c.Eps),
				KNorm: w.norm(prefix+"attn_k_norm.weight", c.HeadDim, c.Eps),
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
		} else {
			err = errors.Join(err, layer.Conv.In.Close(), layer.Conv.Out.Close())
		}
		err = errors.Join(err, layer.FFN.Close())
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
		w.err = fmt.Errorf("lfm2: %s has shape %v, want %v", name, weight.Shape, tensor.Shape(shape))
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
			w.err = fmt.Errorf("lfm2: %s: %w", name, err)
		}
		return linear
	}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		w.err = fmt.Errorf("lfm2: %s: %w", name, err)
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
		w.err = fmt.Errorf("lfm2: %s: %w", name, err)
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

func kvHeads(value any, layers, heads int) ([]int, error) {
	n := number(value)
	list, ok := value.([]any)
	if ok && len(list) != layers {
		return nil, fmt.Errorf("lfm2: expected %d per-layer KV head counts, got %d", layers, len(list))
	}
	out := make([]int, layers)
	var shared int
	for i := range out {
		if ok {
			n = number(list[i])
		}
		if n < 0 || n > heads || (n > 0 && heads%n != 0) || (n > 0 && shared != 0 && n != shared) {
			return nil, fmt.Errorf("lfm2: unsupported KV head count %d at layer %d", n, i)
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
