package nlp

import (
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

type quantInkling2 struct {
	layout                                 inkling2Layout
	embedding, output                      gguf.QuantTensor
	embeddingNorm, outputNorm, outputQuery []float32
	layers                                 []inkling2Layer
}

type inkling2Layer struct {
	q, k, v, out, gate, relative, sink gguf.QuantTensor
	kTaps, vTaps                       gguf.QuantTensor
	norm                               [3][]float32
	qGain, relativeGain, relativeBias  []float32
	kConv, vConv, outConv, ffnConv     []float32
	attentionQuery, ffnQuery, ffnNorm  []float32
	messageQuery                       []float32
	controls                           [4]inkling2Control
	router                             gguf.QuantTensor
	selectBias, gateUpScale, downScale []float32
	gateUp, down                       []gguf.QuantTensor
}

type inkling2Control struct{ down, gain, forget gguf.QuantTensor }

type inkling2GGUF map[string]gguf.QuantTensor

func (weights inkling2GGUF) tensor(name string, shape ...int) (gguf.QuantTensor, error) {
	q := weights[name]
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

func loadQuantInkling2(raw *gguf.RawFileHandle) (*quantInkling2, error) {
	layout, err := inkling2LayoutFromGGUF(raw.Metadata)
	if err != nil {
		return nil, err
	}
	if layout.dim > math.MaxInt/2 {
		return nil, fmt.Errorf("nlp: invalid Inkling 2 residual width")
	}
	weights := inkling2GGUF(raw.Tensors)
	m := &quantInkling2{layout: layout, layers: make([]inkling2Layer, layout.layers)}
	m.embedding, err = weights.tensor("token_embd.weight", layout.paddedVocab, layout.dim)
	if err != nil {
		return nil, err
	}
	m.output, err = weights.tensor("output.weight", layout.paddedVocab, layout.dim)
	if err != nil {
		return nil, err
	}
	// GGUF pads the output to a tile boundary. Only score the tokenizer's vocabulary.
	outStride := len(m.output.Data) / layout.paddedVocab
	m.output.Data = m.output.Data[:outStride*layout.vocab]
	m.output.Shape = tensor.Shape{layout.vocab, layout.dim}
	for _, field := range []struct {
		name string
		dst  *[]float32
	}{
		{"token_embd_norm.weight", &m.embeddingNorm}, {"output_norm.weight", &m.outputNorm}, {"output_res_query.weight", &m.outputQuery},
	} {
		*field.dst, err = weights.floats(field.name, layout.dim)
		if err != nil {
			return nil, err
		}
	}
	for i := range m.layers {
		if err := weights.loadLayer(&m.layers[i], i, layout); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func (weights inkling2GGUF) loadLayer(l *inkling2Layer, index int, c inkling2Layout) error {
	prefix := "blk." + strconv.Itoa(index) + "."
	s := c.physical[index]
	if s.headDim > math.MaxInt/s.heads || c.relativeDim > math.MaxInt/s.heads || s.hidden > math.MaxInt/2 || c.convTaps > math.MaxInt/s.kvHeads {
		return fmt.Errorf("nlp: Inkling 2 weight layer %d dimensions overflow", index)
	}
	qWidth, kvWidth := s.heads*s.headDim, s.kvHeads*s.headDim
	for _, field := range []struct {
		name       string
		dst        *gguf.QuantTensor
		rows, cols int
	}{
		{"attn_q.weight", &l.q, qWidth, c.dim}, {"attn_k.weight", &l.k, kvWidth, c.dim},
		{"attn_v.weight", &l.v, kvWidth, c.dim}, {"attn_output.weight", &l.out, c.dim, qWidth},
		{"attn_gate.weight", &l.gate, qWidth, c.dim}, {"attn_rel.weight", &l.relative, c.relativeDim * s.heads, c.dim},
		{"attn_sink_proj.weight", &l.sink, s.heads, c.dim}, {"ffn_gate_inp.weight", &l.router, c.experts, c.dim},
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
		{"attn_q_clip.weight", &l.qGain, []int{s.heads, s.headDim}}, {"attn_rel_clip.weight", &l.relativeGain, []int{s.heads, c.relativeDim}},
		{"attn_rel_bias.weight", &l.relativeBias, []int{s.relativeRows, c.relativeDim}},
		{"attn_k_conv.weight", &l.kConv, []int{kvWidth, c.convTaps}}, {"attn_v_conv.weight", &l.vConv, []int{kvWidth, c.convTaps}},
		{"attn_post_conv.weight", &l.outConv, []int{c.dim, c.convTaps}}, {"ffn_post_conv.weight", &l.ffnConv, []int{c.dim, c.convTaps}},
		{"ffn_res_query.weight", &l.ffnQuery, []int{c.dim}}, {"ffn_norm.weight", &l.ffnNorm, []int{c.dim}},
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
		{"exp_probs_b.bias", &l.selectBias}, {"ffn_gate_up_exps.scale", &l.gateUpScale}, {"ffn_down_exps.scale", &l.downScale},
	} {
		if _, ok := weights[prefix+field.name]; !ok {
			continue
		}
		v, err := weights.floats(prefix+field.name, c.experts)
		if err != nil {
			return err
		}
		*field.dst = v
	}
	var err error
	if s.window == 0 {
		for i, channel := range []string{"q", "k", "v"} {
			l.norm[i], err = weights.floats(prefix+"attn_"+channel+"_inp_norm.weight", c.dim)
			if err != nil {
				return err
			}
		}
		l.kTaps, err = weights.tensor(prefix+"attn_k_conv_proj.weight", c.convTaps*s.kvHeads, c.dim)
		if err != nil {
			return err
		}
		l.vTaps, err = weights.tensor(prefix+"attn_v_conv_proj.weight", c.convTaps*s.kvHeads, c.dim)
		if err != nil {
			return err
		}
	} else {
		l.norm[0], err = weights.floats(prefix+"attn_norm.weight", c.dim)
		if err != nil {
			return err
		}
		l.norm[1], l.norm[2] = l.norm[0], l.norm[0]
	}
	if index > 0 {
		shape := []int{3, c.dim}
		if s.window > 0 {
			shape = []int{c.dim}
		}
		l.attentionQuery, err = weights.floats(prefix+"attn_res_query.weight", shape...)
		if err != nil {
			return err
		}
	}
	if index >= c.coreStart && index < c.coreEnd {
		l.messageQuery, err = weights.floats(prefix+"loop_msg_query.weight", len(l.controls), c.dim)
		if err != nil {
			return err
		}
		for i, channel := range []string{"q", "k", "v", "ffn"} {
			name := prefix + "loop_" + channel + "_ctrl_"
			ctrl := &l.controls[i]
			ctrl.down, err = weights.tensor(name+"down.weight", c.gateRank, 2*c.dim)
			if err != nil {
				return err
			}
			ctrl.gain, err = weights.tensor(name+"gain.weight", c.dim, c.gateRank)
			if err != nil {
				return err
			}
			ctrl.forget, err = weights.tensor(name+"forget.weight", c.dim, c.gateRank)
			if err != nil {
				return err
			}
		}
	}
	l.gateUp, err = weights.experts(prefix+"ffn_gate_up_exps.weight", c.experts, 2*s.hidden, c.dim)
	if err != nil {
		return err
	}
	l.down, err = weights.experts(prefix+"ffn_down_exps.weight", c.experts, c.dim, s.hidden)
	return err
}

func (weights inkling2GGUF) experts(name string, count, out, in int) ([]gguf.QuantTensor, error) {
	q, err := weights.tensor(name, count, out, in)
	if err != nil {
		return nil, err
	}
	stride := len(q.Data) / count
	bank := make([]gguf.QuantTensor, count)
	shape := tensor.Shape{out, in}
	for i := range bank {
		bank[i] = gguf.QuantTensor{Data: q.Data[i*stride : (i+1)*stride], GGType: q.GGType, Shape: shape}
	}
	return bank, nil
}
