package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// QuantBert is a [Bert] encoder whose six projection matrices per layer stay in
// ggml block-quantized byte storage instead of full-precision tensors. It is the
// memory-efficient inference form for a BERT, RoBERTa, or DistilBERT loaded from
// Hugging Face: load with [BertFromHF], [RobertaFromHF], or [DistilBertFromHF],
// then call [QuantizeBert].
//
// The forward preserves BERT's exact structure: f32 token/position/segment
// embeddings and LayerNorms; separately quantized q/k/v/o projections around
// bidirectional attention; and a quantized two-layer GELU FFN. Keeping the small
// embeddings, biases, and norm parameters in f32 avoids spending accuracy where
// little memory is saved. The large 2-D projection weights are [nn.QuantLinear]
// byte blocks and are never retained as float matrices, so callers may release
// the source [Bert] after conversion. Inference-only: quantized weights bypass
// autograd.
type QuantBert struct {
	Config BertConfig        // encoder geometry copied from the source BERT
	TokEmb *tensor.Tensor    // token lookup table [vocab,dim]
	PosEmb *tensor.Tensor    // position lookup table [maxPos,dim]
	SegEmb *tensor.Tensor    // optional segment lookup table [typeVocab,dim]
	EmbLN  *nn.LayerNorm     // normalization after adding the embeddings
	Layers []*QuantBertLayer // encoder layers in forward order
}

// QuantBertLayer holds the encoded projections and float32 statistics for
// one bidirectional, post-normalized BERT layer.
type QuantBertLayer struct {
	Wq     *nn.QuantLinear // query projection
	Wk     *nn.QuantLinear // key projection
	Wv     *nn.QuantLinear // value projection
	Wo     *nn.QuantLinear // attention output projection
	Bq     *tensor.Tensor  // optional query bias
	Bk     *tensor.Tensor  // optional key bias
	Bv     *tensor.Tensor  // optional value bias
	Bo     *tensor.Tensor  // optional attention output bias
	AttnLN *nn.LayerNorm   // normalization after the attention residual
	W1     *nn.QuantLinear // feed-forward expansion
	W2     *nn.QuantLinear // feed-forward contraction
	B1     *tensor.Tensor  // optional feed-forward expansion bias
	B2     *tensor.Tensor  // optional feed-forward contraction bias
	FFNLN  *nn.LayerNorm   // normalization after the feed-forward residual
}

// QuantizeBert converts a float [Bert] into persistent block-quantized inference
// storage. qt controls the accuracy/memory trade-off; Q8_0 is the near-lossless
// INT8 choice used for loaded Hugging Face BERT inference, while the other
// [gguf.QuantType] values provide lower-bit variants. Every projection's input
// dimension must be a multiple of qt's block size (32 for Q8_0/Q4_0 and 256 for
// the k-quants); standard BERT widths such as 768 satisfy Q8_0 directly.
//
// Conversion is offline: it temporarily reads the source float weights to emit
// the byte blocks, but QuantBert itself retains only those bytes for the six large
// projections per layer. Small lookup tables, one-dimensional biases, and norm
// parameters are copied to f32.
func QuantizeBert(m *Bert, qt gguf.QuantType) (*QuantBert, error) {
	if m == nil {
		return nil, fmt.Errorf("nlp: QuantizeBert nil model")
	}
	mkQ := func(w *tensor.Tensor) (*nn.QuantLinear, error) {
		if w == nil || w.Ndim() != 2 {
			return nil, fmt.Errorf("expected rank-2 projection, got %v", shapeOf(w))
		}
		in, out := w.Shape()[0], w.Shape()[1] // GoAI [in,out]
		weight, err := gguf.Quantize(transpose2D(w), qt)
		if err != nil {
			return nil, err
		}
		return &nn.QuantLinear{Weight: weight, QT: qt, In: in, Out: out}, nil
	}

	q := &QuantBert{
		Config: m.Config,
		TokEmb: f32Clone(m.TokEmb),
		PosEmb: f32Clone(m.PosEmb),
		SegEmb: f32CloneIf(m.SegEmb),
		EmbLN:  f32LayerNorm(m.EmbLN),
	}
	for i, l := range m.Layers {
		if l == nil || l.Attn == nil {
			return nil, fmt.Errorf("nlp: QuantizeBert layer %d missing attention", i)
		}
		qb := &QuantBertLayer{
			Bq:     f32CloneIf(l.Attn.Bias["q"]),
			Bk:     f32CloneIf(l.Attn.Bias["k"]),
			Bv:     f32CloneIf(l.Attn.Bias["v"]),
			Bo:     f32CloneIf(l.Attn.Bias["o"]),
			AttnLN: f32LayerNorm(l.AttnLN),
			B1:     f32CloneIf(l.B1),
			B2:     f32CloneIf(l.B2),
			FFNLN:  f32LayerNorm(l.FFNLN),
		}
		var err error
		for _, item := range []struct {
			name string
			src  *tensor.Tensor
			dst  **nn.QuantLinear
		}{
			{"Wq", l.Attn.Wq, &qb.Wq}, {"Wk", l.Attn.Wk, &qb.Wk},
			{"Wv", l.Attn.Wv, &qb.Wv}, {"Wo", l.Attn.Wo, &qb.Wo},
			{"W1", l.W1, &qb.W1}, {"W2", l.W2, &qb.W2},
		} {
			if *item.dst, err = mkQ(item.src); err != nil {
				return nil, fmt.Errorf("nlp: QuantizeBert layer %d %s: %w", i, item.name, err)
			}
		}
		q.Layers = append(q.Layers, qb)
	}
	return q, nil
}

// Forward runs the quantized bidirectional encoder and returns contextual hidden
// states [seq,dim]. segments follows [Bert.Forward]: nil means all-zero segment ids,
// and DistilBERT ignores it because its segment table is absent.
func (b *QuantBert) Forward(ctx *backend.Context, tokens, segments []int) (*tensor.Tensor, error) {
	x, err := b.embed(ctx, tokens, segments)
	if err != nil {
		return nil, err
	}
	attn := backend.AttnAttrs{Heads: b.Config.Heads, Causal: false}
	for _, l := range b.Layers {
		q, err := quantProjBias(ctx, x, l.Wq, l.Bq)
		if err != nil {
			return nil, err
		}
		k, err := quantProjBias(ctx, x, l.Wk, l.Bk)
		if err != nil {
			return nil, err
		}
		v, err := quantProjBias(ctx, x, l.Wv, l.Bv)
		if err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 variadic exec1, resource-only 1-alloc no wallclock
		h, err := exec1(ctx, backend.OpMHA, attn, q, k, v)
		if err != nil {
			return nil, err
		}
		if h, err = quantProjBias(ctx, h, l.Wo, l.Bo); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 variadic exec1, resource-only 1-alloc no wallclock
		if x, err = exec1(ctx, backend.OpAdd, nil, x, h); err != nil {
			return nil, err
		}
		if x, err = l.AttnLN.Forward(ctx, x); err != nil {
			return nil, err
		}

		if h, err = quantProjBias(ctx, x, l.W1, l.B1); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 variadic exec1, resource-only 1-alloc no wallclock
		if h, err = exec1(ctx, backend.OpGELU, nil, h); err != nil {
			return nil, err
		}
		if h, err = quantProjBias(ctx, h, l.W2, l.B2); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 variadic exec1, resource-only 1-alloc no wallclock
		if x, err = exec1(ctx, backend.OpAdd, nil, x, h); err != nil {
			return nil, err
		}
		if x, err = l.FFNLN.Forward(ctx, x); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Close releases any device-resident copies of the quantized projection weights.
// It is idempotent; the host-side byte blocks remain available for CPU fallback.
func (b *QuantBert) Close() error {
	var first error
	for _, l := range b.Layers {
		for _, w := range []*nn.QuantLinear{l.Wq, l.Wk, l.Wv, l.Wo, l.W1, l.W2} {
			if w != nil {
				if err := w.Close(); err != nil && first == nil {
					first = err
				}
			}
		}
	}
	return first
}

func (b *QuantBert) embed(ctx *backend.Context, tokens, segments []int) (*tensor.Tensor, error) {
	seq := len(tokens)
	if seq == 0 || b.Config.PosOffset+seq > b.Config.MaxPos {
		return nil, fmt.Errorf("nlp: bert sequence length %d (+offset %d) outside (0,%d]", seq, b.Config.PosOffset, b.Config.MaxPos)
	}
	if segments != nil && len(segments) != seq {
		return nil, fmt.Errorf("nlp: bert segments length %d != tokens %d", len(segments), seq)
	}
	tokIdx := tensor.New(b.TokEmb.Dtype(), tensor.Shape{seq})
	posIdx := tensor.New(b.PosEmb.Dtype(), tensor.Shape{seq})
	for i, token := range tokens {
		if token < 0 || token >= b.Config.Vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, b.Config.Vocab)
		}
		tokIdx.SetF64(float64(token), i)
		posIdx.SetF64(float64(b.Config.PosOffset+i), i)
	}
	et, err := exec1(ctx, backend.OpEmbed, nil, b.TokEmb, tokIdx)
	if err != nil {
		return nil, err
	}
	ep, err := exec1(ctx, backend.OpEmbed, nil, b.PosEmb, posIdx)
	if err != nil {
		return nil, err
	}
	x, err := exec1(ctx, backend.OpAdd, nil, et, ep)
	if err != nil {
		return nil, err
	}
	if b.SegEmb != nil {
		segIdx := tensor.New(b.SegEmb.Dtype(), tensor.Shape{seq})
		if segments != nil {
			for i, segment := range segments {
				segIdx.SetF64(float64(segment), i)
			}
		}
		es, err := exec1(ctx, backend.OpEmbed, nil, b.SegEmb, segIdx)
		if err != nil {
			return nil, err
		}
		if x, err = exec1(ctx, backend.OpAdd, nil, x, es); err != nil {
			return nil, err
		}
	}
	return b.EmbLN.Forward(ctx, x)
}

func (b *QuantBert) projectionBytes() int {
	var n int
	for _, l := range b.Layers {
		for _, w := range []*nn.QuantLinear{l.Wq, l.Wk, l.Wv, l.Wo, l.W1, l.W2} {
			n += len(w.Weight)
		}
	}
	return n
}

func shapeOf(t *tensor.Tensor) tensor.Shape {
	if t == nil {
		return nil
	}
	return t.Shape()
}
