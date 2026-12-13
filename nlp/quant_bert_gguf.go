package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// QuantBertFromGGUF loads a bidirectional BERT encoder. Projections borrow
// their encoded bytes from raw, which must remain open until Close.
func QuantBertFromGGUF(raw *gguf.RawFileHandle) (*QuantBert, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp: missing BERT GGUF")
	}
	if arch := raw.Metadata["general.architecture"]; arch != "bert" {
		return nil, fmt.Errorf("nlp: expected bert GGUF architecture, got %v", arch)
	}
	if raw.Metadata["bert.attention.causal"] == true {
		return nil, fmt.Errorf("nlp: BERT GGUF requires bidirectional attention")
	}
	var cfg BertConfig
	var inter int
	for _, item := range []struct {
		key string
		dst *int
	}{
		{"embedding_length", &cfg.Dim}, {"context_length", &cfg.MaxPos},
		{"attention.head_count", &cfg.Heads}, {"block_count", &cfg.Layers},
		{"feed_forward_length", &inter},
	} {
		key := "bert." + item.key
		value, err := metaInt(raw.Metadata, key)
		if err != nil || value < 1 {
			return nil, fmt.Errorf("nlp: BERT GGUF requires positive %s", key)
		}
		*item.dst = value
	}
	if cfg.Dim%cfg.Heads != 0 || cfg.Layers > len(raw.Tensors) {
		return nil, fmt.Errorf("nlp: invalid BERT head or layer geometry")
	}
	cfg.Eps = metaFloat(raw.Metadata, "bert.attention.layer_norm_epsilon", 1e-12)
	if cfg.Eps <= 0 || math.IsNaN(cfg.Eps) || math.IsInf(cfg.Eps, 0) {
		return nil, fmt.Errorf("nlp: invalid BERT layer norm epsilon %g", cfg.Eps)
	}
	if heads, err := metaInt(raw.Metadata, "bert.attention.head_count_kv"); err == nil && heads != cfg.Heads {
		return nil, fmt.Errorf("nlp: BERT GGUF requires equal query and KV head counts")
	}
	var loadErr error
	tensorData := func(name string, shape ...int) gguf.QuantTensor {
		weight := raw.Tensors[name]
		if loadErr == nil && !slices.Equal(weight.Shape, shape) {
			loadErr = fmt.Errorf("nlp: BERT GGUF %s has shape %v, want %v", name, weight.Shape, tensor.Shape(shape))
		}
		return weight
	}
	decode := func(name string, shape ...int) *tensor.Tensor {
		weight := tensorData(name, shape...)
		if loadErr != nil {
			return nil
		}
		data, err := weight.Dequantize()
		if err != nil {
			loadErr = fmt.Errorf("nlp: BERT GGUF %s: %w", name, err)
		}
		return data
	}
	table := func(name string, required bool) (*tensor.Tensor, int) {
		weight, ok := raw.Tensors[name]
		if !required && !ok {
			return nil, 0
		}
		if len(weight.Shape) != 2 || weight.Shape[0] <= 0 {
			if loadErr == nil {
				loadErr = fmt.Errorf("nlp: BERT GGUF %s must have shape [rows,%d]", name, cfg.Dim)
			}
			return nil, 0
		}
		rows := weight.Shape[0]
		return decode(name, rows, cfg.Dim), rows
	}
	norm := func(name string) *nn.LayerNorm {
		return &nn.LayerNorm{Gamma: decode(name+".weight", cfg.Dim), Beta: decode(name+".bias", cfg.Dim), Eps: cfg.Eps}
	}
	proj := func(name string, in, out int) (*nn.QuantLinear, *tensor.Tensor) {
		key := name + ".weight"
		weight := tensorData(key, out, in)
		if loadErr != nil {
			return nil, nil
		}
		if err := weight.GatherRowsF32(nil, nil); err != nil {
			loadErr = fmt.Errorf("nlp: BERT GGUF %s: %w", key, err)
			return nil, nil
		}
		q := &nn.QuantLinear{Weight: weight.Data, QT: gguf.QuantType(weight.GGType), In: in, Out: out}
		if pages, offset, ok := raw.MappedTensorPages(key); ok {
			var err error
			q, err = nn.NewMappedQuantLinear(weight, pages, offset)
			if err != nil {
				loadErr = fmt.Errorf("nlp: BERT GGUF %s: %w", key, err)
			}
		}
		bias := name + ".bias"
		if _, ok := raw.Tensors[bias]; ok {
			return q, decode(bias, out)
		}
		return q, nil
	}
	m := &QuantBert{}
	m.TokEmb, cfg.Vocab = table("token_embd.weight", true)
	m.PosEmb = decode("position_embd.weight", cfg.MaxPos, cfg.Dim)
	m.SegEmb, cfg.TypeVocab = table("token_types.weight", false)
	m.EmbLN = norm("token_embd_norm")
	m.Config = cfg
	dim := cfg.Dim
	for i := 0; i < cfg.Layers && loadErr == nil; i++ {
		prefix := fmt.Sprintf("blk.%d.", i)
		layer := &QuantBertLayer{}
		layer.Wq, layer.Bq = proj(prefix+"attn_q", dim, dim)
		layer.Wk, layer.Bk = proj(prefix+"attn_k", dim, dim)
		layer.Wv, layer.Bv = proj(prefix+"attn_v", dim, dim)
		layer.Wo, layer.Bo = proj(prefix+"attn_output", dim, dim)
		layer.AttnLN = norm(prefix + "attn_output_norm")
		layer.W1, layer.B1 = proj(prefix+"ffn_up", dim, inter)
		layer.W2, layer.B2 = proj(prefix+"ffn_down", inter, dim)
		layer.FFNLN = norm(prefix + "layer_output_norm")
		m.Layers = append(m.Layers, layer)
	}
	if loadErr != nil {
		return nil, loadErr
	}
	return m, nil
}
