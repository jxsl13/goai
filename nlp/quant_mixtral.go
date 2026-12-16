package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// QuantMixtral is a [Mixtral] whose projection weights stay QUANTIZED (nn.QuantLinear)
// and are never materialized as full-precision matrices — the memory-efficient form of a
// llama.cpp-quantized Mixtral checkpoint, the sparse-MoE sibling of [QuantLlama]
// (§T149). Its attention is byte-for-byte the QuantLlama recipe — f32 RMSNorm gains,
// quantized q/k/v/o projections, RoPE, grouped-query attention — while each block's
// feed-forward is a sparse Mixture-of-Experts: a small f32 router scores E experts per
// token, the top-k (2 for Mixtral) are selected with renormalized softmax weights, and
// ONLY those experts' quantized SwiGLU FFNs run ([QuantMoE]). Activations are f32 —
// quantized-inference precision, which also engages the f32-only GPU kernels.
// Inference-only: the quantized weights are frozen and bypass the tape.
//
// For readers new to MoE inference: a Mixtral block stores 8 expert FFNs but each token
// uses only 2 of them, so ~¾ of the FFN weights are idle per token. Keeping the experts
// quantized AND skipping the unrouted ones is exactly where a 47B-parameter Mixtral
// becomes runnable: memory shrinks by the quantization factor and decode compute by
// k/E on the FFNs, the dominant cost.
//
// Load a llama.cpp-quantized checkpoint with [QuantMixtralFromGGUF], or quantize a
// float model with [QuantizeMixtral].
type QuantMixtral struct {
	Config          MixtralConfig        // geometry: dims, heads, expert count (see MixtralConfig)
	TokEmb          *tensor.Tensor       // [vocab, dim] f32 token embedding; nil when stored in mapped GGUF
	Blocks          []*QuantMixtralBlock // the quantized attention + sparse-MoE blocks
	Norm            *nn.RMSNorm          // final pre-logits RMSNorm (f32 gain)
	Out             *nn.QuantLinear      // quantized output projection (In=dim, Out=vocab)
	mappedEmbedding *gguf.QuantTensor
}

// QuantMixtralBlock is one pre-norm QuantMixtral block: f32 RMSNorm gains, quantized
// Llama-style attention projections, and a sparse-MoE FFN with quantized experts. The
// optional Qwen attention tensors are projection biases and per-head query/key
// RMSNorms applied before RoPE.
type QuantMixtralBlock struct {
	AttnNorm       *nn.RMSNorm     // RMSNorm before attention (f32 gain)
	Wq, Wk, Wv, Wo *nn.QuantLinear // quantized attention projections
	Bq, Bk, Bv     *tensor.Tensor  // optional Qwen2 attention biases
	QNorm, KNorm   *nn.RMSNorm     // optional per-head QK-norm before RoPE; nil otherwise
	FFNNorm        *nn.RMSNorm     // RMSNorm before the FFN (f32 gain)
	MoE            *QuantMoE       // sparse-MoE FFN with quantized experts
}

// QuantMoE is the quantized twin of [nn.SparseMoE] for inference: an f32 router plus E
// quantized SwiGLU experts, evaluated sparsely — only the experts some token actually
// routes to run.
//
// The router stays in FULL PRECISION (a plain f32 [dim, E] matrix, x·Router → gate
// logits), not a QuantLinear. Two reasons, both matching the wider conventions:
// llama.cpp NEVER quantizes blk.N.ffn_gate_inp.weight (llama-quant.cpp excludes it from
// quantization — real quantized Mixtral GGUFs store it F32/F16), and GoAI's quantized
// models keep every tiny, precision-sensitive tensor in f32 (norm gains, biases,
// QK-norms — see [QuantBlock]). The router is both: E·dim parameters (~0.01% of a
// block) whose output decides the DISCRETE top-k expert choice, where a quantization
// wobble near a routing tie would swap experts rather than nudge a logit.
//
// Routing uses [nn.TopKGating] by default, with renormalization over the
// selected experts. RawWeightsScale enables Qwen2-MoE's raw softmax weights.
// Expert outputs are combined in ascending expert order.
type QuantMoE struct {
	Router  *tensor.Tensor    // [dim, E] f32 gate projection — never quantized (see type doc)
	Experts []*nn.QuantSwiGLU // E quantized SwiGLU experts (dim → hidden → dim)
	TopK    int               // experts per token (2 for Mixtral)
	// RawWeightsScale selects unnormalized softmax weights when positive.
	RawWeightsScale      float64
	Shared               *nn.QuantSwiGLU // optional shared expert
	SharedGate           *tensor.Tensor  // optional [dim, 1] sigmoid gate for the shared expert
	selectionBias        []float32
	sigmoidGate          bool
	selectionWeightScale float64
}

// Forward routes x [T, dim] through the top-k experts per token and returns the mixed
// output [T, dim]. During eager float32 prefill each expert receives the tokens
// routed to it. For one host row the selected experts can run concurrently;
// their results are combined in expert order. Recording and explicit backend
// routing use the individual multiply and add operations.
func (m *QuantMoE) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	routed, err := m.forwardRouted(ctx, x)
	if err != nil || m.Shared == nil {
		return routed, err
	}
	shared, err := m.Shared.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	if m.SharedGate != nil {
		gate, err := exec1(ctx, backend.OpMatMul, nil, x, m.SharedGate)
		if err != nil {
			return nil, err
		}
		gate, err = exec1(ctx, backend.OpSigmoid, nil, gate)
		if err != nil {
			return nil, err
		}
		shared, err = exec1(ctx, backend.OpMul, nil, shared, gate)
		if err != nil {
			return nil, err
		}
	}
	return exec1(ctx, backend.OpAdd, nil, routed, shared)
}

func (m *QuantMoE) route(logits []float64) ([]int, []float64) {
	if m.selectionBias != nil {
		return routeWithSelectionBias(logits, m.selectionBias, m.TopK, m.sigmoidGate, true, m.selectionWeightScale)
	}
	selected, weights := nn.TopKGating(logits, m.TopK)
	if m.RawWeightsScale > 0 && len(selected) != 0 {
		peak := logits[selected[0]]
		var sum float64
		for _, logit := range logits {
			sum += math.Exp(logit - peak)
		}
		for i, expert := range selected {
			weights[i] = math.Exp(logits[expert]-peak) / sum * m.RawWeightsScale
		}
	}
	return selected, weights
}

// routeWithSelectionBias ranks activated scores with the selection bias. The weights
// preserve the original probabilities, normalized over the selected experts.
func routeWithSelectionBias(logits []float64, bias []float32, topK int, sigmoid, normalize bool, scale float64) ([]int, []float64) {
	probs := make([]float32, len(logits))
	scores := make([]float64, len(logits))
	if sigmoid {
		for i, logit := range logits {
			probs[i] = float32(1 / (1 + math.Exp(-logit)))
		}
	} else {
		peak := slices.Max(logits)
		var total float32
		for i, logit := range logits {
			probs[i] = float32(math.Exp(logit - peak))
			total += probs[i]
		}
		for i := range probs {
			probs[i] /= total
		}
	}
	for i, prob := range probs {
		scores[i] = float64(prob + bias[i])
	}
	selected, weights := nn.TopKGating(scores, topK)
	total := float32(1)
	if normalize {
		total = 0
		for _, expert := range selected {
			total += probs[expert]
		}
		total = max(total, 0x1p-14)
	}
	for i, expert := range selected {
		weights[i] = float64(probs[expert]/total) * scale
	}
	return selected, weights
}

// ForwardRouted returns the mix of the top-k routed experts for x [T, dim]
// without the shared expert. Decoders that run the shared expert elsewhere,
// such as a Metal decoder that keeps routed experts in host memory, use it.
func (m *QuantMoE) ForwardRouted(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	return m.forwardRouted(ctx, x)
}

func (m *QuantMoE) forwardRouted(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	logits, err := exec1(ctx, backend.OpMatMul, nil, x, m.Router) // [T, E] f32 gate logits
	if err != nil {
		return nil, err
	}
	tks, e := logits.Shape()[0], logits.Shape()[1]

	if tks == 1 && m.RawWeightsScale == 0 && m.selectionBias == nil {
		if y, used, err := nn.TryQuantMoERow(ctx, x, logits, m.Experts, m.TopK); used || err != nil {
			return y, err
		}
	}

	if (tks > 1 || m.selectionBias != nil) && m.TopK > 0 && m.TopK < e && x.Dtype() == tensor.F32 && logits.Dtype() == tensor.F32 &&
		ctx != nil && ctx.Recorder == nil && !ctx.HasOpBackendOverrides() {
		return m.forwardRoutedRows(ctx, x, logits)
	}

	// Per-token top-k routing. TopKGating's weights ARE the renormalized combine
	// weights (softmax over the raw logits, renormalized over the selected set) —
	// the exact coefficients nn.SparseMoE uses on both its dense and sparse paths.
	weight := tensor.New(x.Dtype(), tensor.Shape{tks, e}) // 0 for unselected
	used := make([]bool, e)
	row := make([]float64, e)
	for t := range tks {
		//perfscan:ignore PS1001 MoE router logit read T×E; dwarfed by expert-FFN matmuls
		for i := range e {
			row[i] = logits.AtF64(t, i)
		}
		selected, weights := m.route(row)
		//perfscan:ignore PS1001 router weight scatter over TopK selected; tiny vs expert FFNs
		for j, i := range selected {
			weight.SetF64(weights[j], t, i)
			used[i] = true
		}
	}

	// Evaluate ONLY the used experts and accumulate y = Σ_i weight[:,i] ⊙ expert_i(x) —
	// the same OpMul-then-OpAdd sequence as nn.SparseMoE.ForwardDecode, so the decode
	// and full-sequence paths of QuantMixtral share one kernel recipe bit for bit.
	var y *tensor.Tensor
	for i := range e {
		if !used[i] {
			continue
		}
		out, err := m.Experts[i].Forward(ctx, x) // [T, dim]
		if err != nil {
			return nil, err
		}
		wcol, err := weight.Slice(1, i, i+1) // [T, 1] column of expert i's weights
		if err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 OpMul weight-combine dispatch; dwarfed by expert Forward
		term, err := exec1(ctx, backend.OpMul, nil, out, wcol.Contiguous())
		if err != nil {
			return nil, err
		}
		if y == nil {
			y = term
		} else {
			//perfscan:ignore PS6017 OpAdd expert-accumulate dispatch; dwarfed by expert FFNs
			if y, err = exec1(ctx, backend.OpAdd, nil, y, term); err != nil {
				return nil, err
			}
		}
	}
	return y, nil
}

func (m *QuantMoE) forwardRoutedRows(ctx *backend.Context, x, logits *tensor.Tensor) (*tensor.Tensor, error) {
	tokens, experts := logits.Shape()[0], logits.Shape()[1]
	routes := make([][]backend.ExpertToken, experts)
	scores := make([]float64, experts)
	raw := logits.Contiguous().Storage().F32()
	for t := range tokens {
		for e, logit := range raw[t*experts : (t+1)*experts] {
			scores[e] = float64(logit)
		}
		selected, weights := m.route(scores)
		for j, e := range selected {
			routes[e] = append(routes[e], backend.ExpertToken{Row: t, Weight: float32(weights[j])})
		}
	}

	if fused, ok := ctx.Backend.(backend.RoutedQ4KSwiGLU); ok {
		if out, used, err := m.tryRoutedQ4K(fused, x, routes); used || err != nil {
			return out, err
		}
	}
	if kernel := hostmoe.Select(ctx, x, experts); kernel != nil && ctx.Backend == backend.Default() {
		if hostRoutes := m.hostPrefillRoutes(routes, x.Shape()[1]); hostRoutes != nil {
			return kernel(x, hostRoutes, func(e int, batch *tensor.Tensor) (*tensor.Tensor, error) {
				return m.Experts[e].Forward(ctx, batch)
			})
		}
	}
	src := x.Contiguous()
	dim := x.Shape()[1]
	input := src.Storage().F32()
	var result *tensor.Tensor
	for e, rows := range routes {
		if len(rows) == 0 {
			continue
		}
		batch := src
		if len(rows) < tokens {
			batch = tensor.NewOn(x.Device(), tensor.F32, tensor.Shape{len(rows), dim})
			packed := batch.Storage().F32()
			for i, r := range rows {
				copy(packed[i*dim:(i+1)*dim], input[r.Row*dim:(r.Row+1)*dim])
			}
		}
		y, err := m.Experts[e].Forward(ctx, batch)
		if err != nil {
			return nil, err
		}
		width := y.Shape()[1]
		if result == nil {
			result = tensor.NewOn(ctx.Device(), tensor.F32, tensor.Shape{tokens, width})
		} else if result.Shape()[1] != width {
			return nil, fmt.Errorf("nlp: quantized expert %d returned width %d, want %d", e, width, result.Shape()[1])
		}
		out, values := result.Storage().F32(), y.Contiguous().Storage().F32()
		for i, r := range rows {
			dst := out[r.Row*width : (r.Row+1)*width]
			for j, v := range values[i*width : (i+1)*width] {
				dst[j] += float32(r.Weight * v)
			}
		}
	}
	return result, nil
}

// The host kernel reduces into input-width rows. Other expert output widths
// use the general gather and combine path.
func (m *QuantMoE) hostPrefillRoutes(routes [][]backend.ExpertToken, width int) [][]hostmoe.Route {
	hostRoutes := make([][]hostmoe.Route, len(routes))
	for expert, group := range routes {
		if len(group) == 0 {
			continue
		}
		if m.Experts[expert].Down.Out != width {
			return nil
		}
		batch := make([]hostmoe.Route, len(group))
		for i, route := range group {
			batch[i] = hostmoe.Route{Row: route.Row, Weight: float64(route.Weight)}
		}
		hostRoutes[expert] = batch
	}
	return hostRoutes
}

func (m *QuantMoE) tryRoutedQ4K(fused backend.RoutedQ4KSwiGLU, x *tensor.Tensor, routes [][]backend.ExpertToken) (*tensor.Tensor, bool, error) {
	var weights []backend.Q4KExpert
	dim, hidden := x.Shape()[1], 0
	for i, rows := range routes {
		if len(rows) == 0 {
			continue
		}
		expert := m.Experts[i]
		g, u, d := expert.Gate, expert.Up, expert.Down
		if g.QT != gguf.Q4_K || u.QT != g.QT || d.QT != g.QT ||
			g.In != dim || u.In != dim || d.Out != dim || u.Out != g.Out || d.In != g.Out ||
			(hidden != 0 && hidden != g.Out) {
			return nil, false, nil
		}
		hidden = g.Out
		weights = append(weights, backend.Q4KExpert{Gate: g.Weight, Up: u.Weight, Down: d.Weight, Tokens: rows})
	}
	return fused.RoutedQ4KSwiGLU(x, weights, hidden, m.TopK)
}

// Close frees any device-resident weight buffers held by the expert projections. Idempotent.
func (m *QuantMoE) Close() error {
	var first error
	for _, ex := range m.Experts {
		if ex != nil {
			if err := ex.Close(); err != nil && first == nil {
				first = err
			}
		}
	}
	if m.Shared != nil {
		if err := m.Shared.Close(); first == nil {
			first = err
		}
	}
	return first
}

// QuantizeMixtral builds a QuantMixtral from a float Mixtral by quantizing every large
// linear projection to qt (the ggml block layout): the attention q/k/v/o, every
// expert's gate/up/down, and the output head — the tensors that carry essentially all
// the weights and compute. Kept in f32, exactly as [QuantizeLlama] keeps them: the
// RMSNorm gains, the token embedding, the optional QK-norm gains, and — the MoE-specific
// addition — the ROUTER (see [QuantMoE] for why the router is never quantized; llama.cpp
// makes the same choice for ffn_gate_inp). Each quantized projection's inner dimension
// must be a multiple of qt's block size (32 for Q8_0/Q4_0, 256 for the k-quants).
func QuantizeMixtral(m *Mixtral, qt gguf.QuantType) (*QuantMixtral, error) {
	mkQ := func(w *tensor.Tensor) (*nn.QuantLinear, error) {
		in, out := w.Shape()[0], w.Shape()[1] // GoAI [in, out]
		bytes, err := gguf.Quantize(transpose2D(w), qt)
		if err != nil {
			return nil, err
		}
		return &nn.QuantLinear{Weight: bytes, QT: qt, In: in, Out: out}, nil
	}
	q := &QuantMixtral{Config: m.Config, TokEmb: f32Clone(m.TokEmb), Norm: f32RMSNorm(m.Norm)}
	for _, b := range m.Blocks {
		qb := &QuantMixtralBlock{AttnNorm: f32RMSNorm(b.AttnNorm), FFNNorm: f32RMSNorm(b.FFNNorm)}
		if b.QNorm != nil {
			qb.QNorm = f32RMSNorm(b.QNorm)
		}
		if b.KNorm != nil {
			qb.KNorm = f32RMSNorm(b.KNorm)
		}
		var err error
		if qb.Wq, err = mkQ(b.Wq); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeMixtral Wq: %w", err)
		}
		if qb.Wk, err = mkQ(b.Wk); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeMixtral Wk: %w", err)
		}
		if qb.Wv, err = mkQ(b.Wv); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeMixtral Wv: %w", err)
		}
		if qb.Wo, err = mkQ(b.Wo); err != nil {
			return nil, fmt.Errorf("nlp: QuantizeMixtral Wo: %w", err)
		}
		moe := &QuantMoE{Router: f32Clone(b.MoE.Router.W), TopK: b.MoE.TopK}
		for e, ex := range b.MoE.Experts {
			gate, err := mkQ(ex.Wgate)
			if err != nil {
				return nil, fmt.Errorf("nlp: QuantizeMixtral expert %d gate: %w", e, err)
			}
			up, err := mkQ(ex.Wup)
			if err != nil {
				return nil, fmt.Errorf("nlp: QuantizeMixtral expert %d up: %w", e, err)
			}
			down, err := mkQ(ex.Wdown)
			if err != nil {
				return nil, fmt.Errorf("nlp: QuantizeMixtral expert %d down: %w", e, err)
			}
			moe.Experts = append(moe.Experts, &nn.QuantSwiGLU{Gate: gate, Up: up, Down: down})
		}
		qb.MoE = moe
		q.Blocks = append(q.Blocks, qb)
	}
	out, err := mkQ(m.Out)
	if err != nil {
		return nil, fmt.Errorf("nlp: QuantizeMixtral output: %w", err)
	}
	q.Out = out
	return q, nil
}

// MappedEmbedding returns the raw embedding table and whether it is available.
// Keep the GGUF handle open while reading these rows.
func (m *QuantMixtral) MappedEmbedding() (gguf.QuantTensor, bool) {
	if m.mappedEmbedding == nil {
		return gguf.QuantTensor{}, false
	}
	return *m.mappedEmbedding, true
}

func (m *QuantMixtral) embedMappedRows(tokens []int) (*tensor.Tensor, error) {
	x := tensor.New(tensor.F32, tensor.Shape{len(tokens), m.Config.Dim})
	if err := m.mappedEmbedding.GatherRowsF32(x.Storage().F32(), tokens); err != nil {
		return nil, err
	}
	return x, nil
}

func (m *QuantMixtral) embedPrompt(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	if m.mappedEmbedding != nil {
		return m.embedMappedRows(tokens)
	}
	idx := tensor.New(m.TokEmb.Dtype(), tensor.Shape{len(tokens)})
	for i, token := range tokens {
		if token < 0 || token >= m.Config.Vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, m.Config.Vocab)
		}
		idx.SetF64(float64(token), i)
	}
	return exec1(ctx, backend.OpEmbed, nil, m.TokEmb, idx)
}

// Forward runs the quantized model on the token ids, returning logits [seq, vocab]. It
// mirrors Mixtral's forward exactly — RMSNorm, RoPE, GQA, residual adds — but every
// projection is a quantized in-kernel matmul in f32, and the MoE FFN runs the SAME
// sparse top-k evaluation as [QuantMixtral.DecodeStep] ([QuantMoE.Forward], the
// batched analog of the float model's Prefill sparseFFN path), so the full-sequence
// and KV-cached decode paths share one kernel sequence.
func (m *QuantMixtral) Forward(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	x, err := m.forwardHidden(ctx, tokens, nil)
	if err != nil {
		return nil, err
	}
	return m.logitsFromHidden(ctx, x)
}

func (m *QuantMixtral) forwardHidden(ctx *backend.Context, tokens []int, captureKV func(int, *tensor.Tensor, *tensor.Tensor)) (*tensor.Tensor, error) {
	cfg := m.Config
	seq := len(tokens)
	if seq == 0 || seq > cfg.Ctx {
		return nil, fmt.Errorf("nlp: Mixtral prompt length %d outside (0,%d]", seq, cfg.Ctx)
	}
	x, err := m.embedPrompt(ctx, tokens)
	if err != nil {
		return nil, err
	}
	kv := cfg.kvHeads()
	attn := backend.AttnAttrs{Heads: cfg.Heads, KVHeads: kv, Causal: true}
	for layer, b := range m.Blocks {
		// Llama-family attention sublayer.
		xb, err := b.AttnNorm.Forward(ctx, x)
		if err != nil {
			return nil, err
		}
		q, err := b.Wq.Forward(ctx, xb)
		if err != nil {
			return nil, err
		}
		k, err := b.Wk.Forward(ctx, xb)
		if err != nil {
			return nil, err
		}
		v, err := b.Wv.Forward(ctx, xb)
		if err != nil {
			return nil, err
		}
		if q, k, v, err = b.applyAttentionExtras(ctx, q, k, v, cfg.Heads, kv); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6016,PS6017 RoPEAttrs literal per-layer; invariant-only, RoPE-op dominated | OpRoPE dispatch in forward loop; op-dominated
		if q, err = exec1(ctx, backend.OpRoPE, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: cfg.Heads}, q); err != nil {
			return nil, err
		}
		//perfscan:ignore PS6016,PS6017 RoPEAttrs literal per-layer; invariant-only, RoPE-op dominated | OpRoPE dispatch in forward loop; op-dominated
		if k, err = exec1(ctx, backend.OpRoPE, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: kv}, k); err != nil {
			return nil, err
		}
		if captureKV != nil {
			captureKV(layer, k, v)
		}
		//perfscan:ignore PS6017 OpMHA dispatch in forward loop; attention-dominated
		a, err := exec1(ctx, backend.OpMHA, attn, q, k, v)
		if err != nil {
			return nil, err
		}
		o, err := b.Wo.Forward(ctx, a)
		if err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 OpAdd residual dispatch; negligible vs layer GEMMs
		if x, err = exec1(ctx, backend.OpAdd, nil, x, o); err != nil {
			return nil, err
		}
		// sparse-MoE FFN sublayer: top-k routing, only the routed experts run
		xf, err := b.FFNNorm.Forward(ctx, x)
		if err != nil {
			return nil, err
		}
		ff, err := b.MoE.Forward(ctx, xf)
		if err != nil {
			return nil, err
		}
		//perfscan:ignore PS6017 OpAdd residual dispatch; negligible vs MoE FFN
		if x, err = exec1(ctx, backend.OpAdd, nil, x, ff); err != nil {
			return nil, err
		}
	}
	return x, nil
}

func (b *QuantMixtralBlock) applyAttentionExtras(ctx *backend.Context, q, k, v *tensor.Tensor, heads, kvHeads int) (*tensor.Tensor, *tensor.Tensor, *tensor.Tensor, error) {
	extras := QuantBlock{Bq: b.Bq, Bk: b.Bk, Bv: b.Bv, QNorm: b.QNorm, KNorm: b.KNorm}
	return prepareQuantQKV(ctx, &extras, q, k, v, heads, kvHeads)
}

func (m *QuantMixtral) logitsFromHidden(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	var err error
	if x, err = m.Norm.Forward(ctx, x); err != nil {
		return nil, err
	}
	return m.Out.Forward(ctx, x)
}

// Close frees every device-resident weight buffer held by the model's quantized
// projections (attention, every expert, the output head). Idempotent; call it when done
// with the model to release GPU memory promptly (otherwise the buffers are reclaimed
// only at process exit).
func (m *QuantMixtral) Close() error {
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
		if b.MoE != nil {
			note(b.MoE.Close())
		}
	}
	if m.Out != nil {
		note(m.Out.Close())
	}
	return first
}
