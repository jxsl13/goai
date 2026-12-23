package nlp

import (
	"errors"
	"fmt"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
)

const (
	qwen4Arch       = "qwen4exp"
	qwen4NGramTable = "per_layer_token_embd.weight"
)

// QuantQwen4FromGGUF loads a Qwen4 checkpoint (architecture "qwen4exp"). Keep
// raw open while using the model.
//
// The n-gram table is larger than the other weights that a token needs and
// each token uses only a few of its rows. The model therefore reads those rows
// from the checkpoint file and leaves the rest on disk.
func QuantQwen4FromGGUF(raw *gguf.RawFileHandle) (*QuantQwen4, error) {
	meta := raw.Metadata
	if arch, _ := meta[ggufArch].(string); arch != qwen4Arch {
		return nil, fmt.Errorf("nlp: GGUF general.architecture=%q, want %s", arch, qwen4Arch)
	}
	key := func(suffix string) string { return qwen4Arch + "." + suffix }
	g, err := qwen35GGUFGeometry(meta, qwen4Arch, meta[key(ggufExpertCnt)] != nil)
	if err != nil {
		return nil, err
	}
	c := Qwen4Config{Qwen35Config: g.Qwen35Config, NGramLayer: -1}
	c.SigmoidGate = true
	for _, f := range []struct {
		dst *int
		key string
	}{
		{&c.Streams, "hyper_connection.count"}, {&c.StreamRank, "hyper_connection.low_rank"},
	} {
		if *f.dst, err = metaPositiveInt(meta, key(f.key)); err != nil {
			return nil, err
		}
	}
	if err := qwen4IndexGeometry(meta, key, &c); err != nil {
		return nil, err
	}

	t := qwen35Tensors{tensors: raw.Tensors}
	tok, err := t.get("token_embd.weight", 0, c.Dim)
	if err != nil {
		return nil, err
	}
	if err := tok.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: qwen4 GGUF token_embd.weight rows cannot be gathered: %w", err)
	}
	c.Vocab = tok.Shape[0]
	m := &QuantQwen4{}
	if err := m.openNGrams(raw, key, &c); err != nil {
		return nil, err
	}
	m.Config = c
	m.TokEmb = tok
	if err := m.load(t, g); err != nil {
		if m.files != nil {
			err = errors.Join(err, m.files.Close())
		}
		return nil, err
	}
	return m, nil
}

func qwen4IndexGeometry(meta map[string]any, key func(string) string, c *Qwen4Config) (err error) {
	name := key("attention.compress_ratios")
	if meta[name] == nil {
		return nil
	}
	ratios, _ := meta[name].([]any)
	if len(ratios) < c.Layers {
		return fmt.Errorf("nlp: GGUF %s has %d entries for %d layers", name, len(ratios), c.Layers)
	}
	for l, v := range ratios[:c.Layers] {
		ratio, err := metaInt(map[string]any{name: v}, name)
		if err != nil {
			return err
		}
		if c.Recurrent[l] {
			continue
		}
		if ratio < 0 || ratio == 1 || (c.IndexBlock != 0 && ratio != c.IndexBlock) {
			return fmt.Errorf("nlp: GGUF %s needs one block size above 1 for all attention layers, got %v", name, ratios)
		}
		c.IndexBlock = ratio
	}
	if c.IndexBlock == 0 {
		return nil
	}
	if c.IndexHeads, err = metaPositiveInt(meta, key("attention.indexer.head_count")); err != nil {
		return err
	}
	if c.IndexDim, err = metaPositiveInt(meta, key("attention.indexer.key_length")); err != nil {
		return err
	}
	if c.IndexBudget, err = metaPositiveInt(meta, key("attention.indexer.top_k")); err != nil {
		return err
	}
	if c.IndexBudget%c.IndexBlock != 0 || c.RopeDim > c.IndexDim {
		return fmt.Errorf("nlp: qwen4 GGUF indexer selects %d positions in blocks of %d and rotates %d of %d channels",
			c.IndexBudget, c.IndexBlock, c.RopeDim, c.IndexDim)
	}
	return nil
}

// openNGrams reads the settings of the n-gram layer and opens its table.
func (m *QuantQwen4) openNGrams(raw *gguf.RawFileHandle, key func(string) string, c *Qwen4Config) (err error) {
	name := key("ple.layers")
	layers, _ := raw.Metadata[name].([]any)
	if len(layers) == 0 {
		return nil
	}
	if len(layers) > 1 {
		return fmt.Errorf("nlp: GGUF %s lists %d layers, only one is supported", name, len(layers))
	}
	if c.NGramLayer, err = metaInt(map[string]any{name: layers[0]}, name); err != nil {
		return err
	}
	if c.NGramLayer < 0 || c.NGramLayer >= c.Layers {
		return fmt.Errorf("nlp: GGUF %s %d is outside %d layers", name, c.NGramLayer, c.Layers)
	}
	if c.NGramKernel, err = metaPositiveInt(raw.Metadata, key("ple.conv_kernel")); err != nil {
		return err
	}
	if m.NGrams, err = Qwen4NGramEmbeddingFromGGUF(raw.Metadata, raw.Tensors); err != nil {
		return err
	}
	c.NGramSize = len(m.NGrams.multipliers)
	if m.files, err = raw.OpenTensorReader(); err != nil {
		return err
	}
	if m.rows, err = m.files.Section(qwen4NGramTable); err != nil {
		return errors.Join(err, m.files.Close())
	}
	return nil
}

func (m *QuantQwen4) load(t qwen35Tensors, g qwen35Geometry) (err error) {
	c := m.Config
	wide := c.Streams * c.Dim
	head := "output.weight"
	if _, ok := t.tensors[head]; !ok {
		head = "token_embd.weight"
	}
	if m.Out, err = t.linear(head, c.Vocab, c.Dim); err != nil {
		return err
	}
	m.base = QuantQwen35{Config: c.Qwen35Config, TokEmb: m.TokEmb, Out: m.Out}
	if m.Head, err = t.qwen4Mix("output_hc_", c, true); err != nil {
		return err
	}
	for l := range c.Layers {
		p := fmt.Sprintf("blk.%d.", l)
		layer := &QuantQwen4Layer{QuantQwen35Layer: &QuantQwen35Layer{}}
		if err := t.block(layer.QuantQwen35Layer, p, c.Qwen35Config, g.moe, g.sharedHidden, c.Recurrent[l]); err != nil {
			return err
		}
		if layer.MixerMix, err = t.qwen4Mix(p+"hc_attn_", c, false); err != nil {
			return err
		}
		if layer.FFNMix, err = t.qwen4Mix(p+"hc_ffn_", c, false); err != nil {
			return err
		}
		if layer.Attn != nil && c.IndexBlock > 0 {
			if layer.Index, err = t.qwen4Index(p+"indexer.", c); err != nil {
				return err
			}
		}
		if l == c.NGramLayer {
			if layer.NGram, err = t.qwen4NGram(p+"ple_", wide, m.NGrams.Width(), c); err != nil {
				return err
			}
		}
		m.Layers = append(m.Layers, layer)
		m.base.Layers = append(m.base.Layers, layer.QuantQwen35Layer)
	}
	return nil
}

func (t qwen35Tensors) qwen4Mix(p string, c Qwen4Config, head bool) (*QuantQwen4Mix, error) {
	wide := c.Streams * c.Dim
	w := &QuantQwen4Mix{}
	var err error
	if w.Norm, err = t.vec(p+"norm.weight", wide); err != nil {
		return nil, err
	}
	if w.Up, err = t.linear(p+"up.weight", wide, c.StreamRank); err != nil {
		return nil, err
	}
	if _, packed := t.tensors[p+"down_inject.weight"]; packed && !head {
		w.DownInject, err = t.linear(p+"down_inject.weight", c.StreamRank+c.Streams, wide)
		return w, err
	}
	if w.Down, err = t.linear(p+"down.weight", c.StreamRank, wide); err != nil || head {
		return w, err
	}
	w.Inject, err = t.linear(p+"inject.weight", c.Streams, wide)
	return w, err
}

func (t qwen35Tensors) qwen4Index(p string, c Qwen4Config) (*QuantQwen4Index, error) {
	w := &QuantQwen4Index{}
	return w, errors.Join(
		t.into(&w.Q, p+"q_proj.weight", c.IndexHeads*c.IndexDim, c.Dim),
		t.into(&w.K, p+"k_proj.weight", c.IndexDim, c.Dim),
		t.vecInto(&w.QNorm, p+"q_norm.weight", c.IndexDim),
		t.vecInto(&w.KNorm, p+"k_norm.weight", c.IndexDim),
	)
}

func (t qwen35Tensors) qwen4NGram(p string, wide, in int, c Qwen4Config) (*QuantQwen4NGram, error) {
	w := &QuantQwen4NGram{}
	return w, errors.Join(
		t.into(&w.Key, p+"key.weight", wide, in),
		t.into(&w.Value, p+"value.weight", c.Dim, in),
		t.vecInto(&w.KeyNorm, p+"norm_key.weight", wide),
		t.vecInto(&w.QueryNorm, p+"norm_query.weight", wide),
		t.vecInto(&w.ConvNorm, p+"norm_conv.weight", wide),
		t.vecInto(&w.Conv, p+"conv1d.weight", wide*c.NGramKernel),
	)
}

func (t qwen35Tensors) into(dst **nn.QuantLinear, name string, out, in int) (err error) {
	*dst, err = t.linear(name, out, in)
	return err
}

func (t qwen35Tensors) vecInto(dst *[]float32, name string, n int) error {
	v, err := t.vec(name, n)
	*dst = slices.Clone(v)
	return err
}
