package nlp

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// QuantLlama is a Llama that keeps its projection weights QUANTIZED (nn.QuantLinear) and never
// materializes them as full-precision matrices — the memory-efficient, GPU-accelerated form of
// a quantized model (§T149). Its forward is identical to Llama.ForwardFromEmbed except every
// linear projection (attn q/k/v/o, the FFN, the output head) is an in-kernel dequantized matmul
// that runs on the active accelerator when it accelerates the quant type (else the CPU
// fallback). Everything runs in f32 — quantized-inference activations — which is also what lets
// the GPU ops engage (the accelerators are f32-only). Inference-only: the quantized weights are
// frozen and bypass the tape.
type QuantLlama struct {
	Config LlamaConfig     // model hyperparameters
	TokEmb *tensor.Tensor  // [vocab, dim] f32 token embedding
	Blocks []*QuantBlock   // stacked transformer blocks with quantized projections
	Norm   *nn.RMSNorm     // final pre-logits RMSNorm (f32 gain)
	Out    *nn.QuantLinear // quantized output projection (In=dim, Out=vocab)

	RMSNormGroups int // one or zero uses full-width RMSNorm
	mappedEmbed   *gguf.QuantTensor
}

// MappedEmbedding returns the compact token embedding, when present.
func (m *QuantLlama) MappedEmbedding() (gguf.QuantTensor, bool) {
	if m.mappedEmbed == nil {
		return gguf.QuantTensor{}, false
	}
	return *m.mappedEmbed, true
}

// QuantBlock is a QuantLlama transformer block: float RMSNorm gains, quantized attention
// projections and a quantized SwiGLU FFN. The optional Qwen extensions mirror LlamaBlock:
// q/k/v projection biases (Qwen2/Qwen2.5) and per-head QK-norm gains (Qwen3) stay in f32 —
// they are tiny 1-D tensors that real quantized GGUFs also keep unquantized (llama.cpp only
// block-quantizes 2-D matrices). All are nil for plain Llama/Mistral, which keeps the
// forward byte-identical to the pre-Qwen quantized path.
type QuantBlock struct {
	AttnNorm       *nn.RMSNorm     // RMSNorm before attention (f32 gain)
	Wq, Wk, Wv, Wo *nn.QuantLinear // quantized attention projections
	Bq, Bk, Bv     *tensor.Tensor  // optional f32 q/k/v projection biases (Qwen2 family); nil otherwise
	QNorm, KNorm   *nn.RMSNorm     // optional per-head q/k RMSNorm before RoPE (Qwen3, f32 gains); nil otherwise
	FFNNorm        *nn.RMSNorm     // RMSNorm before the FFN (f32 gain)
	FFN            *nn.QuantSwiGLU // quantized SwiGLU feed-forward
	// RotaryInterleaved indicates Q/K rows in GGUF's adjacent-pair order.
	RotaryInterleaved bool
	// QKNormAfterRoPE applies QNorm and KNorm to the rotated heads.
	QKNormAfterRoPE bool
}

// QuantizeLlama builds a QuantLlama from a float Llama by quantizing every linear projection to
// qt (the ggml block layout) — the projections carry the bulk of the weights and compute, so
// this is where quantization pays off. RMSNorm gains and the token embedding are kept in f32
// (they are tiny and precision-sensitive). Each projection's inner dimension must be a multiple
// of qt's block size (32 for Q8_0/Q4_0, 256 for the k-quants).
// Attached attention adapters are merged before quantization.
func QuantizeLlama(m *Llama, qt gguf.QuantType) (*QuantLlama, error) {
	mkQ := func(w *tensor.Tensor) (*nn.QuantLinear, error) {
		out, in := w.Shape()[0], w.Shape()[1] // GGUF [out, in]
		bytes, err := gguf.Quantize(w, qt)
		if err != nil {
			return nil, err
		}
		return &nn.QuantLinear{Weight: bytes, QT: qt, In: in, Out: out}, nil
	}
	q := &QuantLlama{Config: m.Config, TokEmb: f32Clone(m.TokEmb), Norm: f32RMSNorm(m.Norm)}
	for _, b := range m.Blocks {
		qb := &QuantBlock{AttnNorm: f32RMSNorm(b.AttnNorm), FFNNorm: f32RMSNorm(b.FFNNorm)}
		// Optional Qwen extensions ride along in f32 (tiny, precision-sensitive — never quantized).
		qb.Bq, qb.Bk, qb.Bv = f32CloneIf(b.Bq), f32CloneIf(b.Bk), f32CloneIf(b.Bv)
		if b.QNorm != nil {
			qb.QNorm = f32RMSNorm(b.QNorm)
		}
		if b.KNorm != nil {
			qb.KNorm = f32RMSNorm(b.KNorm)
		}
		var err error
		if qb.Wq, err = mkQ(b.exportAttention(b.Wq, "q")); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama Wq: %w", err)
		}
		if qb.Wk, err = mkQ(b.exportAttention(b.Wk, "k")); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama Wk: %w", err)
		}
		if qb.Wv, err = mkQ(b.exportAttention(b.Wv, "v")); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama Wv: %w", err)
		}
		if qb.Wo, err = mkQ(b.exportAttention(b.Wo, "o")); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama Wo: %w", err)
		}
		gate, err := mkQ(transpose2D(b.FFN.Wgate))
		if err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama ffn_gate: %w", err)
		}
		up, err := mkQ(transpose2D(b.FFN.Wup))
		if err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama ffn_up: %w", err)
		}
		down, err := mkQ(transpose2D(b.FFN.Wdown))
		if err != nil {
			return nil, fmt.Errorf("nlp: QuantizeLlama ffn_down: %w", err)
		}
		qb.FFN = &nn.QuantSwiGLU{Gate: gate, Up: up, Down: down}
		q.Blocks = append(q.Blocks, qb)
	}
	out, err := mkQ(transpose2D(m.Out))
	if err != nil {
		return nil, fmt.Errorf("nlp: QuantizeLlama output: %w", err)
	}
	q.Out = out
	return q, nil
}

// Forward runs the quantized model on the token ids, returning logits [seq, vocab]. It mirrors
// Llama.ForwardFromEmbed exactly — RMSNorm, RoPE, MHA, residual adds and SwiGLU gating — but
// every projection is a quantized in-kernel matmul, all in f32.
func (m *QuantLlama) Forward(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	hidden, err := m.forwardHidden(ctx, tokens, nil)
	if err != nil {
		return nil, err
	}
	return m.logitsFromHidden(ctx, hidden)
}

func (m *QuantLlama) forwardHidden(ctx *backend.Context, tokens []int, captureKV func(int, *tensor.Tensor, *tensor.Tensor)) (*tensor.Tensor, error) {
	cfg := m.Config
	seq := len(tokens)
	if seq == 0 || seq > cfg.Ctx {
		return nil, fmt.Errorf("nlp: prompt length %d outside (0,%d]", seq, cfg.Ctx)
	}
	x, err := m.embedPrompt(ctx, tokens)
	if err != nil {
		return nil, err
	}
	return m.hiddenFromEmbeddings(ctx, x, captureKV)
}

func (m *QuantLlama) hiddenFromEmbeddings(ctx *backend.Context, x *tensor.Tensor, captureKV func(int, *tensor.Tensor, *tensor.Tensor)) (*tensor.Tensor, error) {
	cfg, seq := m.Config, x.Shape()[0]
	var err error
	// Granite scalars (no-ops for Llama/Qwen/Phi/Gemma where they are 0/1, so this
	// path stays byte-identical for every non-Granite quantized model): the
	// inputs_embeds multiplier, the attention_multiplier replacing 1/√headDim, the
	// residual_multiplier on each sublayer output, and the final logits divisor —
	// applied at the same points and in the same order as Llama.Forward.
	if x, err = scaleScalar(ctx, x, cfg.EmbeddingMult); err != nil {
		return nil, err
	}
	reuseBuffers := canReuseQuantBuffers(ctx)
	normScratch := newQuantNormScratch(x, reuseBuffers)
	kv := cfg.kvHeads()
	attn := backend.AttnAttrs{Heads: cfg.Heads, KVHeads: kv, Causal: true, Scale: cfg.attnScale()}
	valueOnly := seq == 1 && captureKV == nil && canUseStatelessBF16Value(ctx, cfg, kv)
	for layer, b := range m.Blocks {
		xb, err := m.normalize(ctx, b.AttnNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		var a *tensor.Tensor
		if valueOnly {
			a, err = statelessBF16Value(ctx, b, xb, cfg, kv)
			if err != nil {
				return nil, err
			}
		}
		if a == nil {
			q, k, v, err := quantAttentionProjections(ctx, b, xb, cfg.Heads, kv, nil)
			if err != nil {
				return nil, err
			}
			// Qwen2-family q/k/v biases then Qwen3 per-head QK-norm, both BEFORE RoPE — the same
			// order and position as Llama.hiddenFromEmbedCapture; nil fields are byte-identical no-ops.
			if q, k, v, err = prepareQuantQKV(ctx, b, q, k, v, cfg.Heads, kv); err != nil {
				return nil, err
			}
			q, k, err = finishQuantQK(ctx, b, q, k, cfg, 0, reuseBuffers)
			if err != nil {
				return nil, err
			}
			if captureKV != nil {
				captureKV(layer, k, v)
			}
			//perfscan:ignore PS6017 OpMHA exec, attention-dominated resource-micro
			a, err = exec1(ctx, backend.OpMHA, attn, q, k, v)
			if err != nil {
				return nil, err
			}
		}
		o, err := b.Wo.Forward(ctx, a)
		if err != nil {
			return nil, err
		}
		if o, err = scaleScalar(ctx, o, cfg.ResidualMult); err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, o, reuseBuffers); err != nil {
			return nil, err
		}
		xf, err := m.normalize(ctx, b.FFNNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		ff, err := b.FFN.Forward(ctx, xf)
		if err != nil {
			return nil, err
		}
		if ff, err = scaleScalar(ctx, ff, cfg.ResidualMult); err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, ff, reuseBuffers); err != nil {
			return nil, err
		}
	}
	return x, nil
}

func canReuseQuantBuffers(ctx *backend.Context) bool {
	return ctx != nil && ctx.Backend != nil && ctx.Backend.Name() == backend.CPUQ8K &&
		ctx.Recorder == nil && !ctx.HasOpBackendOverrides()
}

func newQuantNormScratch(x *tensor.Tensor, reuse bool) *tensor.Tensor {
	if reuse && x.Dtype() == tensor.F32 && x.Device().Kind() == tensor.KindCPU {
		return tensor.New(tensor.F32, x.Shape())
	}
	return nil
}

func finishQuantQK(ctx *backend.Context, b *QuantBlock, q, k *tensor.Tensor, cfg LlamaConfig, pos int, reuse bool) (*tensor.Tensor, *tensor.Tensor, error) {
	q, k, err := rotateQuantQK(ctx, q, k, cfg, pos, reuse)
	if err != nil || !b.QKNormAfterRoPE {
		return q, k, err
	}
	return normalizeQuantQK(ctx, b, q, k, cfg.Heads, cfg.kvHeads())
}

func rotateQuantQK(ctx *backend.Context, q, k *tensor.Tensor, cfg LlamaConfig, pos int, reuse bool) (*tensor.Tensor, *tensor.Tensor, error) {
	q, err := rotateQuantProjection(ctx, q, cfg.RoPE(cfg.Heads, pos), reuse)
	if err != nil {
		return nil, nil, err
	}
	k, err = rotateQuantProjection(ctx, k, cfg.RoPE(cfg.kvHeads(), pos), reuse)
	return q, k, err
}

// CPUQ8K owns the projected row storage. The rotation reads each pair
// before writing it, so the query and key can be updated in place.
func rotateQuantProjection(ctx *backend.Context, projection *tensor.Tensor, attrs backend.RoPEAttrs, reuse bool) (*tensor.Tensor, error) {
	if reuse && projection.Dtype() == tensor.F32 && projection.Device().Kind() == tensor.KindCPU &&
		projection.IsContiguous() && projection.Offset() == 0 {
		err := backend.ExecuteInto(ctx, backend.OpRoPE, []*tensor.Tensor{projection}, []*tensor.Tensor{projection}, attrs)
		return projection, err
	}
	return exec1(ctx, backend.OpRoPE, attrs, projection)
}

// Eager CPUQ8K consumes each normalized input synchronously, so private
// scratch can be reused after the projection finishes.
func quantRMSNorm(ctx *backend.Context, norm *nn.RMSNorm, x, scratch *tensor.Tensor) (*tensor.Tensor, error) {
	if scratch != nil && x.Dtype() == scratch.Dtype() && x.Shape().Equal(scratch.Shape()) {
		err := backend.ExecuteInto(ctx, backend.OpRMSNorm, []*tensor.Tensor{x, norm.Gamma}, []*tensor.Tensor{scratch}, backend.NormAttrs{Eps: norm.Eps})
		return scratch, err
	}
	return norm.Forward(ctx, x)
}

// Eager CPUQ8K owns the copied embeddings and can reuse them for residual
// updates. Recorded and routed contexts keep separate outputs.
func addQuantResidual(ctx *backend.Context, residual, update *tensor.Tensor, reuse bool) (*tensor.Tensor, error) {
	if reuse && residual.Dtype() == tensor.F32 && residual.Device().Kind() == tensor.KindCPU &&
		residual.IsContiguous() && residual.Offset() == 0 && residual.Shape().Equal(update.Shape()) {
		err := backend.ExecuteInto(ctx, backend.OpAdd, []*tensor.Tensor{residual, update}, []*tensor.Tensor{residual}, nil)
		return residual, err
	}
	return exec2(ctx, backend.OpAdd, nil, residual, update)
}

func (m *QuantLlama) logitsFromHidden(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := m.normalize(ctx, m.Norm, x, nil)
	if err != nil {
		return nil, err
	}
	logits, err := m.Out.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	return divLogits(ctx, logits, m.Config.LogitsScale)
}

// quantAttentionProjections keeps the accelerator and recorded QuantLinear
// routes intact, but coalesces eager CPU M1 Q/K/V row work behind one fan-out.
func quantAttentionProjections(ctx *backend.Context, b *QuantBlock, x *tensor.Tensor, heads, kvHeads int, work *nn.QuantProjectionWorkspace) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	q, k, v, err := quantQKV(ctx, b, x, work)
	if err != nil {
		return nil, nil, nil, err
	}
	if b.RotaryInterleaved {
		q, k = splitRotaryRows(q, heads), splitRotaryRows(k, kvHeads)
	}
	return q, k, v, nil
}

func splitRotaryRows(x *tensor.Tensor, heads int) *tensor.Tensor {
	x = x.Cast(tensor.F32).Contiguous()
	rows, width := x.Shape()[0], x.Shape()[1]
	headDim := width / heads
	y := tensor.New(tensor.F32, x.Shape())
	src, dst := x.Storage().F32()[x.Offset():], y.Storage().F32()
	for i := range rows * heads {
		base := i * headDim
		for pair := range headDim / 2 {
			dst[base+pair] = src[base+2*pair]
			dst[base+headDim/2+pair] = src[base+2*pair+1]
		}
	}
	return y
}

func quantQKV(ctx *backend.Context, b *QuantBlock, x *tensor.Tensor, work *nn.QuantProjectionWorkspace) (_, _, _ *tensor.Tensor, err error) {
	var outs [3]*tensor.Tensor
	var handled bool
	if work == nil {
		outs, handled, err = nn.TryResidentQuantGroup(ctx, x, b.Wq, b.Wk, b.Wv)
	} else {
		outs, handled, err = work.TryGroup(ctx, x, b.Wq, b.Wk, b.Wv)
	}
	if handled || err != nil {
		return outs[0], outs[1], outs[2], err
	}
	if ctx != nil && ctx.Recorder == nil && ctx.Backend != nil &&
		ctx.Backend.Name() == backend.CPU &&
		x.Ndim() == 2 && x.Shape()[0] == 1 && x.Shape()[1] == b.Wq.In &&
		x.Dtype() == tensor.F32 && x.IsContiguous() &&
		b.Wq.In > 0 && b.Wq.Out > 0 && b.Wk.Out > 0 && b.Wv.Out > 0 &&
		b.Wq.In == b.Wk.In && b.Wq.In == b.Wv.In &&
		groupedQKVQuant(b.Wq.QT) && groupedQKVQuant(b.Wk.QT) && groupedQKVQuant(b.Wv.QT) {
		outs, groupedErr := gguf.QMatMulTriple(
			x,
			[3][]byte{b.Wq.Weight, b.Wk.Weight, b.Wv.Weight},
			[3]gguf.QuantType{b.Wq.QT, b.Wk.QT, b.Wv.QT},
			[3]int{b.Wq.Out, b.Wk.Out, b.Wv.Out},
			b.Wq.In,
		)
		if groupedErr != nil {
			return nil, nil, nil, groupedErr
		}
		return outs[0], outs[1], outs[2], nil
	}
	q, err := b.Wq.Forward(ctx, x)
	if err != nil {
		return nil, nil, nil, err
	}
	k, err := b.Wk.Forward(ctx, x)
	if err != nil {
		return nil, nil, nil, err
	}
	v, err := b.Wv.Forward(ctx, x)
	if err != nil {
		return nil, nil, nil, err
	}
	return q, k, v, nil
}

func groupedQKVQuant(qt gguf.QuantType) bool {
	return qt == gguf.Q4_K || qt == gguf.Q6_K
}

// Close frees every device-resident weight buffer held by the model's quantized projections
// (attention, FFN, output head). Idempotent; call it when done with the model to release GPU
// memory promptly (otherwise the buffers are reclaimed only at process exit).
func (m *QuantLlama) Close() error {
	var first error
	note := func(err error) {
		if err != nil && first == nil {
			first = err
		}
	}
	for _, b := range m.Blocks {
		for _, l := range []*nn.QuantLinear{b.Wq, b.Wk, b.Wv, b.Wo} {
			if l != nil {
				note(l.Close())
			}
		}
		if b.FFN != nil {
			note(b.FFN.Close())
		}
	}
	if m.Out != nil {
		note(m.Out.Close())
	}
	return first
}

// prepareQuantQKV applies projection biases and any pre-rotary head norms.
func prepareQuantQKV(ctx *backend.Context, b *QuantBlock, q, k, v *tensor.Tensor, heads, kvHeads int) (_, _, _ *tensor.Tensor, err error) {
	if q, err = addBiasIf(ctx, q, b.Bq); err != nil {
		return nil, nil, nil, err
	}
	if k, err = addBiasIf(ctx, k, b.Bk); err != nil {
		return nil, nil, nil, err
	}
	if v, err = addBiasIf(ctx, v, b.Bv); err != nil {
		return nil, nil, nil, err
	}
	if b.QKNormAfterRoPE {
		return q, k, v, nil
	}
	q, k, err = normalizeQuantQK(ctx, b, q, k, heads, kvHeads)
	return q, k, v, err
}

func normalizeQuantQK(ctx *backend.Context, b *QuantBlock, q, k *tensor.Tensor, heads, kvHeads int) (*tensor.Tensor, *tensor.Tensor, error) {
	q, err := applyQKNorm(ctx, q, b.QNorm, heads)
	if err != nil {
		return nil, nil, err
	}
	k, err = applyQKNorm(ctx, k, b.KNorm, kvHeads)
	return q, k, err
}

// f32CloneIf is f32Clone tolerating nil (absent optional tensors stay nil).
func f32CloneIf(t *tensor.Tensor) *tensor.Tensor {
	if t == nil {
		return nil
	}
	return f32Clone(t)
}

// f32Clone copies a tensor into a fresh F32 tensor of the same shape (quantized inference runs
// in f32, which also engages the f32-only accelerators).
//
// A contiguous, offset-0 source reads straight from its typed backing slice instead of the
// per-element AtF64(Unravel(i)…) path (an index-slice allocation plus a strided dispatch for
// EVERY element). This is bit-identical to the accessor path — float32(float64(v)) round-trips
// exactly for an F32 source, and an F64 source narrows exactly as AtF64→float32 does. f32Clone
// converts the (often large) token-embedding table and every RMSNorm/bias gain at quantization
// time, so the loop showed up as model-load latency; this mirrors nn.fillGen's contiguous
// setup fast path. F16/BF16 sources and any non-contiguous view fall through to the general
// accessor (whose widening carries the correct half-float rounding).
func f32Clone(t *tensor.Tensor) *tensor.Tensor {
	out := tensor.New(tensor.F32, t.Shape())
	dst := out.Storage().F32()
	n := t.Numel()
	if t.IsContiguous() && t.Offset() == 0 {
		switch t.Dtype() {
		case tensor.F32:
			copy(dst, t.Storage().F32()[:n])
			return out
		case tensor.F64:
			src := t.Storage().F64()
			for i := range n {
				dst[i] = float32(src[i])
			}
			return out
		}
	}
	for i := range n {
		dst[i] = float32(t.AtF64(tensor.Unravel(i, t.Shape())...))
	}
	return out
}

// f32RMSNorm returns an RMSNorm with an f32 copy of the gain, so it composes with f32 activations.
func f32RMSNorm(n *nn.RMSNorm) *nn.RMSNorm {
	return &nn.RMSNorm{Gamma: f32Clone(n.Gamma), Eps: n.Eps}
}
