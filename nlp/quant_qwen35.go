package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Qwen35Config is the geometry of a Qwen3.5 hybrid decoder (llama.cpp
// architecture "qwen35"). Three of every four layers are Gated DeltaNet
// recurrences; every fourth is gated grouped-query attention.
type Qwen35Config struct {
	Vocab  int // token vocabulary size
	Dim    int // residual stream width
	Layers int // block count
	Hidden int // SwiGLU inner width

	// Full-attention layers.
	Heads, KVHeads, HeadDim int
	RopeDim                 int     // rotated channels per head (partial rotary)
	RopeBase                float64 // rope.freq_base

	// Gated DeltaNet layers.
	ConvKernel int // causal depthwise conv width
	KeyHeads   int // ssm.group_count
	ValueHeads int // ssm.time_step_rank
	StateDim   int // ssm.state_size: per-head key and value width

	Eps       float32 // RMSNorm epsilon
	Recurrent []bool  // Recurrent[l] reports a Gated DeltaNet layer
}

func (c Qwen35Config) keyDim() int   { return c.KeyHeads * c.StateDim }
func (c Qwen35Config) valueDim() int { return c.ValueHeads * c.StateDim }
func (c Qwen35Config) convDim() int  { return 2*c.keyDim() + c.valueDim() }

// QuantQwen35 runs a llama.cpp-quantized Qwen3.5 checkpoint with its
// projections left in their GGUF block encoding. Load it with
// [QuantQwen35FromGGUF]; decode with [QuantQwen35.NewDecodeState] and
// [QuantQwen35.DecodeStep]. Inference only.
type QuantQwen35 struct {
	Config Qwen35Config        // model geometry
	TokEmb gguf.QuantTensor    // [vocab, dim], rows are dequantized on lookup
	Layers []*QuantQwen35Layer // decoder blocks
	Norm   []float32           // final RMSNorm gain
	Out    *nn.QuantLinear     // output head, [dim] -> [vocab]
}

// QuantQwen35Layer is one pre-norm block. Exactly one of Attn and DeltaNet is set.
type QuantQwen35Layer struct {
	AttnNorm []float32             // RMSNorm gain before the mixer
	PostNorm []float32             // RMSNorm gain before the feed-forward network
	Attn     *QuantQwen35Attention // gated attention mixer, or nil
	DeltaNet *QuantQwen35DeltaNet  // Gated DeltaNet mixer, or nil
	FFN      *nn.QuantSwiGLU       // feed-forward network
}

// QuantQwen35Attention is gated attention: Wq emits each head's query
// followed by its output gate, q and k are RMS-normalized per head before a
// partial NeoX rotation, and the attention output is scaled by sigmoid(gate).
type QuantQwen35Attention struct {
	Wq    *nn.QuantLinear // [dim] -> [Heads, 2*HeadDim], query then gate per head
	Wk    *nn.QuantLinear // [dim] -> [KVHeads*HeadDim]
	Wv    *nn.QuantLinear // [dim] -> [KVHeads*HeadDim]
	Wo    *nn.QuantLinear // [Heads*HeadDim] -> [dim]
	QNorm []float32       // per-head query RMSNorm gain, [HeadDim]
	KNorm []float32       // per-head key RMSNorm gain, [HeadDim]
}

// QuantQwen35DeltaNet is a Gated DeltaNet mixer in llama.cpp's layout.
// When QKVGate is set, QKV and Gate are nil. When BetaAlpha is set, Beta
// and Alpha are nil. Checkpoints may pack either pair independently.
type QuantQwen35DeltaNet struct {
	QKV       *nn.QuantLinear // [dim] -> [q | k | v], the conv input
	Gate      *nn.QuantLinear // [dim] -> [ValueHeads*StateDim], the output gate z
	QKVGate   *nn.QuantLinear // [dim] -> [q | k | v | z], used when QKV and Gate are packed
	Beta      *nn.QuantLinear // [dim] -> [ValueHeads], write strength logits
	Alpha     *nn.QuantLinear // [dim] -> [ValueHeads], decay logits
	BetaAlpha *nn.QuantLinear // [dim] -> [beta | alpha], used when Beta and Alpha are packed
	Out       *nn.QuantLinear // [ValueHeads*StateDim] -> [dim]
	Conv      []float32       // [convDim, ConvKernel], oldest tap first
	DtBias    []float32       // [ValueHeads]
	A         []float32       // [ValueHeads], stored as -exp(A_log)
	Norm      []float32       // [StateDim] gain of the gated output norm
}

// Qwen35DecodeState holds the per-sequence decode state: a growing K/V cache
// for attention layers and a fixed conv window plus delta-rule state matrix
// for recurrent layers.
type Qwen35DecodeState struct {
	pos  int
	k, v [][]float32 // per layer, [pos, KVHeads*HeadDim]
	conv [][]float32 // per layer, [ConvKernel-1, convDim]
	ssm  [][]float32 // per layer, [ValueHeads, StateDim, StateDim], row j holds column j of S
}

// Len reports how many tokens the state has consumed.
func (st *Qwen35DecodeState) Len() int { return st.pos }

// NewDecodeState returns an empty decode state for m.
func (m *QuantQwen35) NewDecodeState() *Qwen35DecodeState {
	c := m.Config
	st := &Qwen35DecodeState{
		k: make([][]float32, c.Layers), v: make([][]float32, c.Layers),
		conv: make([][]float32, c.Layers), ssm: make([][]float32, c.Layers),
	}
	for l, rec := range c.Recurrent {
		if rec {
			st.conv[l] = make([]float32, (c.ConvKernel-1)*c.convDim())
			st.ssm[l] = make([]float32, c.ValueHeads*c.StateDim*c.StateDim)
		}
	}
	return st
}

// qwen35Project applies a quantized projection to one row.
func qwen35Project(ctx *backend.Context, w *nn.QuantLinear, x []float32) ([]float32, error) {
	y, err := w.Forward(ctx, tensor.WrapFloat32(tensor.Shape{1, len(x)}, x))
	if err != nil {
		return nil, err
	}
	return y.Contiguous().Storage().F32(), nil
}

// rmsNormInto writes x/rms(x)·g to dst; dst may alias x.
func rmsNormInto(dst, x, g []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	s := float32(1 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i, v := range x {
		dst[i] = v * s * g[i]
	}
}

func sigmoid32(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
func silu32(x float32) float32    { return x * sigmoid32(x) }

func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// DecodeStep consumes token and returns the next-token logits.
func (m *QuantQwen35) DecodeStep(ctx *backend.Context, st *Qwen35DecodeState, token int) ([]float32, error) {
	c := m.Config
	if len(st.ssm) != c.Layers {
		return nil, fmt.Errorf("nlp: qwen35 decode state has %d layers, model has %d", len(st.ssm), c.Layers)
	}
	if token < 0 || token >= c.Vocab {
		return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, c.Vocab)
	}
	x := make([]float32, c.Dim)
	if err := m.TokEmb.GatherRowsF32(x, []int{token}); err != nil {
		return nil, err
	}
	h := make([]float32, c.Dim)
	for l, layer := range m.Layers {
		rmsNormInto(h, x, layer.AttnNorm, c.Eps)
		var (
			mix []float32
			err error
		)
		if layer.Attn != nil {
			mix, err = m.attentionStep(ctx, st, l, layer.Attn, h)
		} else {
			mix, err = m.deltaNetStep(ctx, st, l, layer.DeltaNet, h)
		}
		if err != nil {
			return nil, fmt.Errorf("nlp: qwen35 layer %d: %w", l, err)
		}
		for i := range x {
			x[i] += mix[i]
		}
		rmsNormInto(h, x, layer.PostNorm, c.Eps)
		ff, err := layer.FFN.Forward(ctx, tensor.WrapFloat32(tensor.Shape{1, c.Dim}, h))
		if err != nil {
			return nil, fmt.Errorf("nlp: qwen35 layer %d ffn: %w", l, err)
		}
		for i, v := range ff.Contiguous().Storage().F32() {
			x[i] += v
		}
	}
	st.pos++
	rmsNormInto(x, x, m.Norm, c.Eps)
	return qwen35Project(ctx, m.Out, x)
}

// attentionStep runs one gated-attention layer for the next position.
func (m *QuantQwen35) attentionStep(ctx *backend.Context, st *Qwen35DecodeState, l int, a *QuantQwen35Attention, h []float32) ([]float32, error) {
	c := m.Config
	hd := c.HeadDim
	qg, err := qwen35Project(ctx, a.Wq, h)
	if err != nil {
		return nil, err
	}
	k, err := qwen35Project(ctx, a.Wk, h)
	if err != nil {
		return nil, err
	}
	v, err := qwen35Project(ctx, a.Wv, h)
	if err != nil {
		return nil, err
	}
	q := make([]float32, c.Heads*hd)
	gate := make([]float32, c.Heads*hd)
	for i := range c.Heads {
		copy(q[i*hd:(i+1)*hd], qg[2*i*hd:])
		copy(gate[i*hd:(i+1)*hd], qg[(2*i+1)*hd:])
		head := q[i*hd : (i+1)*hd]
		rmsNormInto(head, head, a.QNorm, c.Eps)
		ropeNeoxPartial(head, c.RopeDim, st.pos, c.RopeBase)
	}
	for i := range c.KVHeads {
		head := k[i*hd : (i+1)*hd]
		rmsNormInto(head, head, a.KNorm, c.Eps)
		ropeNeoxPartial(head, c.RopeDim, st.pos, c.RopeBase)
	}
	st.k[l] = append(st.k[l], k...)
	st.v[l] = append(st.v[l], v...)

	n := st.pos + 1
	kvw := c.KVHeads * hd
	group := c.Heads / c.KVHeads
	scale := float32(1 / math.Sqrt(float64(hd)))
	out := make([]float32, c.Heads*hd)
	scores := make([]float32, n)
	for i := range c.Heads {
		kh := i / group
		qi := q[i*hd : (i+1)*hd]
		peak := float32(math.Inf(-1))
		for t := range n {
			kt := st.k[l][t*kvw+kh*hd:][:hd]
			var s float32
			for j, qv := range qi {
				s += qv * kt[j]
			}
			s *= scale
			scores[t] = s
			peak = max(peak, s)
		}
		var sum float32
		for t := range n {
			scores[t] = float32(math.Exp(float64(scores[t] - peak)))
			sum += scores[t]
		}
		oi := out[i*hd : (i+1)*hd]
		for t := range n {
			w := scores[t] / sum
			vt := st.v[l][t*kvw+kh*hd:][:hd]
			for j := range oi {
				oi[j] += w * vt[j]
			}
		}
		for j := range oi {
			oi[j] *= sigmoid32(gate[i*hd+j])
		}
	}
	return qwen35Project(ctx, a.Wo, out)
}

// ropeNeoxPartial rotates the first dims channels of head in NeoX order:
// channel i pairs with i+dims/2. Text-only M-RoPE positions are identical
// across sections, so Qwen3.5's interleaved M-RoPE reduces to this.
func ropeNeoxPartial(head []float32, dims, pos int, base float64) {
	half := dims / 2
	for i := range half {
		theta := float64(pos) * math.Pow(base, -2*float64(i)/float64(dims))
		sin, cos := math.Sincos(theta)
		a, b := float64(head[i]), float64(head[i+half])
		head[i] = float32(a*cos - b*sin)
		head[i+half] = float32(a*sin + b*cos)
	}
}

// deltaNetStep runs one Gated DeltaNet layer for the next position,
// following llama.cpp's ggml_gated_delta_net.
func (m *QuantQwen35) deltaNetStep(ctx *backend.Context, st *Qwen35DecodeState, l int, d *QuantQwen35DeltaNet, h []float32) ([]float32, error) {
	c := m.Config
	qkv, z, err := qwen35ProjectPair(ctx, d.QKV, d.Gate, d.QKVGate, h, c.convDim())
	if err != nil {
		return nil, err
	}
	beta, alpha, err := qwen35ProjectPair(ctx, d.Beta, d.Alpha, d.BetaAlpha, h, c.ValueHeads)
	if err != nil {
		return nil, err
	}

	// Causal depthwise conv over [window..., qkv], then SiLU; slide the window.
	kw, cd := c.ConvKernel, c.convDim()
	win := st.conv[l]
	mixed := make([]float32, cd)
	for ch := range cd {
		taps := d.Conv[ch*kw:][:kw]
		s := taps[kw-1] * qkv[ch]
		for t := range kw - 1 {
			s += taps[t] * win[t*cd+ch]
		}
		mixed[ch] = silu32(s)
	}
	copy(win, win[cd:])
	copy(win[(kw-2)*cd:], qkv)

	sd := c.StateDim
	kd := c.keyDim()
	q, k, v := mixed[:kd], mixed[kd:2*kd], mixed[2*kd:]
	for i := range c.KeyHeads {
		l2NormInPlace(q[i*sd:(i+1)*sd], c.Eps)
		l2NormInPlace(k[i*sd:(i+1)*sd], c.Eps)
	}

	scale := float32(1 / math.Sqrt(float64(sd)))
	out := make([]float32, c.valueDim())
	delta := make([]float32, sd)
	for hv := range c.ValueHeads {
		hk := hv % c.KeyHeads // llama.cpp's head broadcast for this layout
		qh, kh, vh := q[hk*sd:][:sd], k[hk*sd:][:sd], v[hv*sd:][:sd]
		b := sigmoid32(beta[hv])
		decay := float32(math.Exp(float64(softplus32(alpha[hv]+d.DtBias[hv]) * d.A[hv])))
		s := st.ssm[l][hv*sd*sd:][:sd*sd]
		for i := range s {
			s[i] *= decay
		}
		for j := range sd {
			row := s[j*sd:][:sd]
			var dot float32
			for i, kv := range kh {
				dot += row[i] * kv
			}
			delta[j] = (vh[j] - dot) * b
		}
		oh := out[hv*sd:][:sd]
		for j := range sd {
			row := s[j*sd:][:sd]
			dj := delta[j]
			var dot float32
			for i, kv := range kh {
				row[i] += kv * dj
				dot += row[i] * qh[i]
			}
			oh[j] = dot * scale
		}
		rmsNormInto(oh, oh, d.Norm, c.Eps)
		for j := range oh {
			oh[j] *= silu32(z[hv*sd+j])
		}
	}
	return qwen35Project(ctx, d.Out, out)
}

func qwen35ProjectPair(ctx *backend.Context, a, b, packed *nn.QuantLinear, x []float32, width int) ([]float32, []float32, error) {
	if packed != nil {
		y, err := qwen35Project(ctx, packed, x)
		if err != nil {
			return nil, nil, err
		}
		return y[:width], y[width:], nil
	}
	left, err := qwen35Project(ctx, a, x)
	if err != nil {
		return nil, nil, err
	}
	right, err := qwen35Project(ctx, b, x)
	return left, right, err
}

// l2NormInPlace scales x to unit L2 norm: x/sqrt(Σx²+eps), as llama.cpp's
// build_gdn_l2_norm does.
func l2NormInPlace(x []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	s := float32(1 / math.Sqrt(float64(ss+eps)))
	for i := range x {
		x[i] *= s
	}
}

// Generate decodes up to maxNew tokens after prompt and returns prompt plus
// the generated tokens.
func (m *QuantQwen35) Generate(prompt []int, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	var gc genConfig
	for _, o := range opts {
		o(&gc)
	}
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	ctx := NewQuantProjectionContext(m.Out)
	st := m.NewDecodeState()
	out := append([]int(nil), prompt...)
	var logits []float32
	for _, tok := range prompt {
		l, err := m.DecodeStep(ctx, st, tok)
		if err != nil {
			return nil, err
		}
		logits = l
	}
	for range maxNew {
		next := sampleToken(s, tensor.WrapFloat32(tensor.Shape{1, len(logits)}, logits), out)
		out = append(out, next)
		if gc.stopEOS(next, s) {
			break
		}
		l, err := m.DecodeStep(ctx, st, next)
		if err != nil {
			return nil, err
		}
		logits = l
	}
	return out, nil
}

// NewQuantProjectionContext returns a context for decoding with quantized
// projections of w's format. Single-row K-quant projections run on the host
// engine when one is registered.
func NewQuantProjectionContext(w *nn.QuantLinear) *backend.Context {
	ctx := backend.NewContext()
	switch ctx.Backend.Name() {
	case backend.CPU, backend.Metal:
		if w != nil && groupedQKVQuant(w.QT) {
			if b, ok := backend.Get(backend.CPUQ8K); ok {
				return ctx.WithBackend(b)
			}
		}
	}
	return ctx
}

// Close releases backend-resident weight copies.
func (m *QuantQwen35) Close() error {
	var first error
	note := func(w interface{ Close() error }) {
		if err := w.Close(); err != nil && first == nil {
			first = err
		}
	}
	for _, l := range m.Layers {
		if a := l.Attn; a != nil {
			for _, w := range []*nn.QuantLinear{a.Wq, a.Wk, a.Wv, a.Wo} {
				note(w)
			}
		}
		if d := l.DeltaNet; d != nil {
			for _, w := range []*nn.QuantLinear{d.QKV, d.Gate, d.QKVGate, d.Beta, d.Alpha, d.BetaAlpha, d.Out} {
				if w != nil {
					note(w)
				}
			}
		}
		note(l.FFN)
	}
	note(m.Out)
	return first
}
