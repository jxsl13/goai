package inkling2

import (
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// Model holds the physical weights shared by all visits to the same layer.
type Model struct {
	Layout                                 Layout
	Embedding, Output                      Projection
	EmbeddingNorm, OutputNorm, OutputQuery []float32
	Layers                                 []Layer
}

// Layer contains the tensors and optional loop controls of a physical layer.
type Layer struct {
	Q, K, V, Out, Gate, Relative, Sink Projection
	KTaps, VTaps                       Projection
	Norm                               [3][]float32
	QGain, RelativeGain, RelativeBias  []float32
	KConv, VConv, OutConv, FFNConv     []float32
	AttentionQuery, FFNQuery, FFNNorm  []float32
	MessageQuery                       []float32
	Controls                           [4]Control
	Router                             Projection
	SelectBias, GateUpScale, DownScale []float32
	GateUp, Down                       []Projection
	ExpertNames                        [5]string
}

// Control contains the low-rank projection and two output gates for a message.
type Control struct{ Down, Gain, Forget Projection }

// Projection retains the validated GGUF tensor name for zero-copy weight mapping.
type Projection struct {
	gguf.QuantTensor
	Name string
}

type inkling2GGUF map[string]gguf.QuantTensor

func (weights inkling2GGUF) tensor(name string, shape ...int) (Projection, error) {
	q := Projection{QuantTensor: weights[name], Name: name}
	if !slices.Equal(q.Shape, shape) {
		return q, fmt.Errorf("nlp: Inkling 2 %s shape %v, want %v", name, q.Shape, shape)
	}
	rows := 1
	for _, n := range shape[:len(shape)-1] {
		if n < 1 || rows > math.MaxInt/n {
			return q, fmt.Errorf("nlp: Inkling 2 %s has an invalid row count", name)
		}
		rows *= n
	}
	matrix := q
	matrix.Shape = tensor.Shape{rows, shape[len(shape)-1]}
	if err := matrix.GatherRowsF32(nil, nil); err != nil {
		return q, fmt.Errorf("nlp: Inkling 2 %s: %w", name, err)
	}
	return q, nil
}

func (weights inkling2GGUF) floats(name string, shape ...int) ([]float32, error) {
	q, err := weights.tensor(name, shape...)
	if err != nil {
		return nil, err
	}
	value, err := q.Dequantize()
	if err != nil {
		return nil, fmt.Errorf("nlp: Inkling 2 %s: %w", name, err)
	}
	return value.Storage().F32(), nil
}

// Load validates the weight layout. The returned projections borrow raw's data.
func Load(raw *gguf.RawFileHandle) (*Model, error) {
	layout, err := ParseLayout(raw.Metadata)
	if err != nil {
		return nil, err
	}
	if layout.Dim > math.MaxInt/2 {
		return nil, fmt.Errorf("nlp: invalid Inkling 2 residual width")
	}
	weights := inkling2GGUF(raw.Tensors)
	m := &Model{Layout: layout, Layers: make([]Layer, layout.Layers)}
	m.Embedding, err = weights.tensor("token_embd.weight", layout.PaddedVocab, layout.Dim)
	if err != nil {
		return nil, err
	}
	m.Output, err = weights.tensor("output.weight", layout.PaddedVocab, layout.Dim)
	if err != nil {
		return nil, err
	}
	// GGUF pads the output to a tile boundary. Only score the tokenizer's vocabulary.
	outStride := len(m.Output.Data) / layout.PaddedVocab
	m.Output.Data = m.Output.Data[:outStride*layout.Vocab]
	m.Output.Shape = tensor.Shape{layout.Vocab, layout.Dim}
	for _, field := range []struct {
		name string
		dst  *[]float32
	}{
		{"token_embd_norm.weight", &m.EmbeddingNorm}, {"output_norm.weight", &m.OutputNorm}, {"output_res_query.weight", &m.OutputQuery},
	} {
		*field.dst, err = weights.floats(field.name, layout.Dim)
		if err != nil {
			return nil, err
		}
	}
	for i := range m.Layers {
		if err := weights.loadLayer(&m.Layers[i], i, layout); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func (weights inkling2GGUF) loadLayer(l *Layer, index int, c Layout) error {
	prefix := "blk." + strconv.Itoa(index) + "."
	s := c.Physical[index]
	if s.HeadDim > math.MaxInt/s.Heads || c.RelativeDim > math.MaxInt/s.Heads || s.Hidden > math.MaxInt/2 || c.ConvTaps > math.MaxInt/s.KVHeads {
		return fmt.Errorf("nlp: Inkling 2 weight layer %d dimensions overflow", index)
	}
	qWidth, kvWidth := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
	for _, field := range []struct {
		name       string
		dst        *Projection
		rows, cols int
	}{
		{"attn_q.weight", &l.Q, qWidth, c.Dim}, {"attn_k.weight", &l.K, kvWidth, c.Dim},
		{"attn_v.weight", &l.V, kvWidth, c.Dim}, {"attn_output.weight", &l.Out, c.Dim, qWidth},
		{"attn_gate.weight", &l.Gate, qWidth, c.Dim}, {"attn_rel.weight", &l.Relative, c.RelativeDim * s.Heads, c.Dim},
		{"attn_sink_proj.weight", &l.Sink, s.Heads, c.Dim}, {"ffn_gate_inp.weight", &l.Router, c.Experts, c.Dim},
	} {
		v, err := weights.tensor(prefix+field.name, field.rows, field.cols)
		if err != nil {
			return err
		}
		*field.dst = v
	}
	for _, field := range []struct {
		name  string
		dst   *[]float32
		shape []int
	}{
		{"attn_q_clip.weight", &l.QGain, []int{s.Heads, s.HeadDim}}, {"attn_rel_clip.weight", &l.RelativeGain, []int{s.Heads, c.RelativeDim}},
		{"attn_rel_bias.weight", &l.RelativeBias, []int{s.RelativeRows, c.RelativeDim}},
		{"attn_k_conv.weight", &l.KConv, []int{kvWidth, c.ConvTaps}}, {"attn_v_conv.weight", &l.VConv, []int{kvWidth, c.ConvTaps}},
		{"attn_post_conv.weight", &l.OutConv, []int{c.Dim, c.ConvTaps}}, {"ffn_post_conv.weight", &l.FFNConv, []int{c.Dim, c.ConvTaps}},
		{"ffn_res_query.weight", &l.FFNQuery, []int{c.Dim}}, {"ffn_norm.weight", &l.FFNNorm, []int{c.Dim}},
	} {
		v, err := weights.floats(prefix+field.name, field.shape...)
		if err != nil {
			return err
		}
		*field.dst = v
	}
	for _, field := range []struct {
		name string
		dst  *[]float32
	}{
		{"exp_probs_b.bias", &l.SelectBias}, {"ffn_gate_up_exps.scale", &l.GateUpScale}, {"ffn_down_exps.scale", &l.DownScale},
	} {
		if _, ok := weights[prefix+field.name]; !ok {
			continue
		}
		v, err := weights.floats(prefix+field.name, c.Experts)
		if err != nil {
			return err
		}
		*field.dst = v
	}
	var err error
	if s.Window == 0 {
		for i, channel := range []string{"q", "k", "v"} {
			l.Norm[i], err = weights.floats(prefix+"attn_"+channel+"_inp_norm.weight", c.Dim)
			if err != nil {
				return err
			}
		}
		l.KTaps, err = weights.tensor(prefix+"attn_k_conv_proj.weight", c.ConvTaps*s.KVHeads, c.Dim)
		if err != nil {
			return err
		}
		l.VTaps, err = weights.tensor(prefix+"attn_v_conv_proj.weight", c.ConvTaps*s.KVHeads, c.Dim)
		if err != nil {
			return err
		}
	} else {
		l.Norm[0], err = weights.floats(prefix+"attn_norm.weight", c.Dim)
		if err != nil {
			return err
		}
		l.Norm[1], l.Norm[2] = l.Norm[0], l.Norm[0]
	}
	if index > 0 {
		shape := []int{3, c.Dim}
		if s.Window > 0 {
			shape = []int{c.Dim}
		}
		l.AttentionQuery, err = weights.floats(prefix+"attn_res_query.weight", shape...)
		if err != nil {
			return err
		}
	}
	if index >= c.CoreStart && index < c.CoreEnd {
		l.MessageQuery, err = weights.floats(prefix+"loop_msg_query.weight", len(l.Controls), c.Dim)
		if err != nil {
			return err
		}
		for i, channel := range []string{"q", "k", "v", "ffn"} {
			name := prefix + "loop_" + channel + "_ctrl_"
			ctrl := &l.Controls[i]
			ctrl.Down, err = weights.tensor(name+"down.weight", c.GateRank, 2*c.Dim)
			if err != nil {
				return err
			}
			ctrl.Gain, err = weights.tensor(name+"gain.weight", c.Dim, c.GateRank)
			if err != nil {
				return err
			}
			ctrl.Forget, err = weights.tensor(name+"forget.weight", c.Dim, c.GateRank)
			if err != nil {
				return err
			}
		}
	}
	l.ExpertNames = [5]string{prefix + "ffn_gate_up_exps.weight", prefix + "ffn_down_exps.weight",
		prefix + "exp_probs_b.bias", prefix + "ffn_gate_up_exps.scale", prefix + "ffn_down_exps.scale"}
	l.GateUp, err = weights.experts(l.ExpertNames[0], c.Experts, 2*s.Hidden, c.Dim)
	if err != nil {
		return err
	}
	l.Down, err = weights.experts(l.ExpertNames[1], c.Experts, c.Dim, s.Hidden)
	return err
}

func (weights inkling2GGUF) experts(name string, count, out, in int) ([]Projection, error) {
	q, err := weights.tensor(name, count, out, in)
	if err != nil {
		return nil, err
	}
	stride := len(q.Data) / count
	bank := make([]Projection, count)
	shape := tensor.Shape{out, in}
	for i := range bank {
		bank[i] = Projection{QuantTensor: gguf.QuantTensor{Data: q.Data[i*stride : (i+1)*stride], GGType: q.GGType, Shape: shape}, Name: name}
	}
	return bank, nil
}
