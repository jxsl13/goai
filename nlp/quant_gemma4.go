package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type quantGemma4 struct {
	dim, context, topK int
	epsilon            float32
	logitCap           float64
	embedding          gguf.QuantTensor
	output             *nn.QuantLinear
	norm               []float32
	layers             []gemma4Layer
}

type gemma4AttentionConfig struct {
	heads, kvHeads, width int
	rotary, window        int
	base                  float64
	factors               []float32
	frequencies           []float64
}

func (a *gemma4AttentionConfig) setFrequencies() {
	a.frequencies = make([]float64, a.rotary/2)
	for i := range a.frequencies {
		f := math.Pow(a.base, -2*float64(i)/float64(a.rotary))
		if len(a.factors) != 0 {
			f /= float64(a.factors[i])
		}
		a.frequencies[i] = f
	}
}

type gemma4Layer struct {
	attention                          gemma4AttentionConfig
	q, k, v, o                         *nn.QuantLinear
	attnNorm, qNorm, kNorm             []float32
	postAttnNorm, ffnNorm, postFFNNorm []float32
	scale                              float32
	ffn                                QuantGeGLU
	routed                             *gemma4Experts
}

type gemma4Experts struct {
	router                   *tensor.Tensor
	routerScale, expertScale []float32
	preNorm, sharedNorm      []float32
	postNorm                 []float32
	experts                  []QuantGeGLU
}

type gemma4Cache struct {
	key, value []float32
}

func gemma4StoreKV(rows *[]float32, position, window, width int, data []float32) []float32 {
	if window > 0 && position >= window {
		// Once the ring wraps, decode attends to all live rows without a
		// position-dependent mask. K and V can stay in their physical order.
		offset := (position % window) * width
		copy((*rows)[offset:], data)
		return (*rows)[offset:][:len(data)]
	}
	start := len(*rows)
	*rows = append(*rows, data...)
	return (*rows)[start:]
}

type gemma4Rotary struct {
	sin, cos []float32
}

func (r *gemma4Rotary) set(frequencies []float64, position int) {
	if cap(r.sin) < len(frequencies) {
		r.sin, r.cos = make([]float32, len(frequencies)), make([]float32, len(frequencies))
	}
	r.sin, r.cos = r.sin[:len(frequencies)], r.cos[:len(frequencies)]
	for i, f := range frequencies {
		s, c := math.Sincos(float64(position) * f)
		r.sin[i], r.cos[i] = float32(s), float32(c)
	}
}

func (r gemma4Rotary) apply(x, gain []float32, width int, epsilon float32) {
	for start := 0; start < len(x); start += width {
		head := x[start : start+width]
		rmsNormInto(head, head, gain, epsilon)
		for i, s := range r.sin {
			j := i + len(r.sin)
			a, b := head[i], head[j]
			c := r.cos[i]
			head[i], head[j] = a*c-b*s, a*s+b*c
		}
	}
}

// gemma4UnitNorm normalizes without a learned per-feature gain.
func gemma4UnitNorm(dst, src []float32, epsilon float32) {
	var sum float32
	for _, v := range src {
		sum += v * v
	}
	scale := float32(1 / math.Sqrt(float64(sum/float32(len(src))+epsilon)))
	for i, v := range src {
		dst[i] = v * scale
	}
}

type gemma4Decode struct {
	cache         []gemma4Cache
	rotary        [2]gemma4Rotary
	state, normed []float32
	expertSum     []float32
	routerLogits  []float64
	routedRows    gemma4RoutedRows
	position      int
}

func (m *quantGemma4) newDecode() *gemma4Decode {
	st := &gemma4Decode{
		cache:  make([]gemma4Cache, len(m.layers)),
		state:  make([]float32, m.dim),
		normed: make([]float32, m.dim),
	}
	if m.topK > 0 {
		st.expertSum = make([]float32, m.dim)
	}
	return st
}

func gemma4Row(x []float32) *tensor.Tensor {
	return tensor.WrapFloat32(tensor.Shape{1, len(x)}, x)
}

func gemma4Data(t *tensor.Tensor) []float32 {
	t = t.Contiguous()
	return t.Storage().F32()[t.Offset():][:t.Numel()]
}

func (m *quantGemma4) decode(ctx *backend.Context, st *gemma4Decode, token int, wantLogits bool) (*tensor.Tensor, error) {
	if st.position >= m.context {
		return nil, fmt.Errorf("nlp: context length %d exhausted", m.context)
	}
	if err := m.embedding.GatherRowsF32(st.state, []int{token}); err != nil {
		return nil, err
	}
	scale := float32(math.Sqrt(float64(m.dim)))
	for i := range st.state {
		st.state[i] *= scale
	}
	var rotaryReady [2]bool
	for i := range m.layers {
		l := &m.layers[i]
		mode := 0
		if l.attention.window > 0 {
			mode = 1
		}
		if !rotaryReady[mode] {
			st.rotary[mode].set(l.attention.frequencies, st.position)
			rotaryReady[mode] = true
		}
		rotary := [1]gemma4Rotary{st.rotary[mode]}
		if err := m.decodeLayer(ctx, st, l, &st.cache[i], rotary[:], st.state, st.normed, i == len(m.layers)-1 && !wantLogits); err != nil {
			return nil, fmt.Errorf("nlp: Gemma 4 layer %d: %w", i, err)
		}
	}
	st.position++
	if !wantLogits {
		return nil, nil
	}
	rmsNormInto(st.normed, st.state, m.norm, m.epsilon)
	out, err := m.output.Forward(ctx, gemma4Row(st.normed))
	if err != nil || m.logitCap == 0 {
		return out, err
	}
	return exec1(ctx, backend.OpSoftCap, backend.SoftCapAttrs{Cap: m.logitCap}, out)
}

func (m *quantGemma4) decodeLayer(ctx *backend.Context, st *gemma4Decode, l *gemma4Layer, cache *gemma4Cache, rope []gemma4Rotary, state, normed []float32, cacheOnly bool) error {
	cfg := l.attention
	rows := len(rope)
	m.normRows(normed, state, l.attnNorm)
	x := tensor.WrapFloat32(tensor.Shape{rows, m.dim}, normed)
	weights := [3]*nn.QuantLinear{l.k, l.v}
	count := 1
	if l.v != nil {
		count++
	}
	if !cacheOnly {
		weights[count] = l.q
		count++
	}
	projections, err := gemma4Project(ctx, x, weights[:count])
	if err != nil {
		return err
	}
	k := gemma4Data(projections[0])
	v := k
	if l.v != nil {
		v = gemma4Data(projections[1])
	}
	kvWidth := cfg.width * cfg.kvHeads
	// Copy the raw V projection before rotating K, including when both
	// originate from the same raw projection in a global layer.
	values := gemma4StoreKV(&cache.value, st.position, cfg.window, kvWidth, v)
	for i := 0; i < len(values); i += cfg.width {
		head := values[i : i+cfg.width]
		gemma4UnitNorm(head, head, m.epsilon)
	}
	for i := range rows {
		rope[i].apply(k[i*kvWidth:][:kvWidth], l.kNorm, cfg.width, m.epsilon)
	}
	gemma4StoreKV(&cache.key, st.position, cfg.window, kvWidth, k)
	if cacheOnly {
		return nil
	}

	qt := projections[count-1]
	q := gemma4Data(qt)
	qWidth := cfg.width * cfg.heads
	for i := range rows {
		rope[i].apply(q[i*qWidth:][:qWidth], l.qNorm, cfg.width, m.epsilon)
	}
	kvShape := tensor.Shape{len(cache.key) / kvWidth, kvWidth}
	attn, err := exec1(ctx, backend.OpMHA, backend.AttnAttrs{
		Heads: cfg.heads, KVHeads: cfg.kvHeads, Causal: rows > 1,
		// OpMHA supplies 1/sqrt(width). Gemma 4 uses a score scale of one.
		Scale: math.Sqrt(float64(cfg.width)),
	}, qt, tensor.WrapFloat32(kvShape, cache.key), tensor.WrapFloat32(kvShape, cache.value))
	if err != nil {
		return err
	}
	return m.finishAttention(ctx, st, l, attn, state, normed)
}

func (m *quantGemma4) finishAttention(ctx *backend.Context, st *gemma4Decode, l *gemma4Layer, attn *tensor.Tensor, state, normed []float32) error {
	rows := attn.Shape()[0]
	proj, err := l.o.Forward(ctx, attn)
	if err != nil {
		return err
	}
	m.normRows(normed, gemma4Data(proj), l.postAttnNorm)
	for i, x := range normed {
		state[i] += x
	}

	m.normRows(normed, state, l.ffnNorm)
	ffn, err := gemma4GeGLU(ctx, &l.ffn, tensor.WrapFloat32(tensor.Shape{rows, m.dim}, normed))
	if err != nil {
		return err
	}
	if r := l.routed; r != nil {
		m.normRows(ffn, ffn, r.sharedNorm)
		if err := m.decodeExperts(ctx, st, r, state, normed, ffn); err != nil {
			return err
		}
	}
	m.normRows(normed, ffn, l.postFFNNorm)
	for i, x := range normed {
		state[i] = (state[i] + x) * l.scale
	}
	return nil
}

func (m *quantGemma4) normRows(dst, src, gain []float32) {
	for start := 0; start < len(src); start += m.dim {
		end := start + m.dim
		rmsNormInto(dst[start:end], src[start:end], gain, m.epsilon)
	}
}

func gemma4Project(ctx *backend.Context, x *tensor.Tensor, weights []*nn.QuantLinear) ([3]*tensor.Tensor, error) {
	var out [3]*tensor.Tensor
	if ctx.Backend.Name() == backend.Metal && len(weights) > 1 {
		group, used, err := nn.TryResidentQuantGroup(ctx, x, weights...)
		if err != nil || used {
			return group, err
		}
	}
	for i, w := range weights {
		y, err := w.Forward(ctx, x)
		if err != nil {
			return out, err
		}
		out[i] = y
	}
	return out, nil
}

// Gemma 4 uses the tanh approximation in both the dense and routed GeGLUs.
func gemma4GeGLU(ctx *backend.Context, f *QuantGeGLU, x *tensor.Tensor) ([]float32, error) {
	projections, err := gemma4Project(ctx, x, []*nn.QuantLinear{f.Gate, f.Up})
	if err != nil {
		return nil, err
	}
	gate, up := projections[0], projections[1]
	h := gemma4Data(gate)
	u := gemma4Data(up)
	for i, g := range h {
		t := float32(math.Tanh(float64(0.7978845608028654 * g * (1 + 0.044715*g*g))))
		h[i] = (0.5 * g * (1 + t)) * u[i]
	}
	down, err := f.Down.Forward(ctx, tensor.WrapFloat32(gate.Shape(), h))
	if err != nil {
		return nil, err
	}
	return gemma4Data(down), nil
}

func (m *quantGemma4) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 || len(prompt) > m.context {
		return nil, fmt.Errorf("nlp: Gemma 4 prompt length must be in [1,%d]", m.context)
	}
	for _, token := range prompt {
		if uint(token) >= uint(m.embedding.Shape[0]) {
			return nil, fmt.Errorf("nlp: Gemma 4 prompt token %d outside vocabulary of %d", token, m.embedding.Shape[0])
		}
	}
	out := append([]int(nil), prompt...)
	maxNew = min(maxNew, m.context-len(prompt))
	if maxNew <= 0 {
		return out, nil
	}
	gc := generation.Resolve(opts)
	ctx := backend.NewContext()
	if gc.Backend != nil {
		ctx = ctx.WithBackend(gc.Backend)
	} else if ctx.Backend.Name() == backend.CPU {
		ctx = NewQuantProjectionContext(m.output)
	}
	st := m.newDecode()
	if err := m.prefillPrefix(ctx, st, prompt[:len(prompt)-1]); err != nil {
		return nil, err
	}
	logits, err := m.decode(ctx, st, prompt[len(prompt)-1], true)
	if err != nil {
		return nil, err
	}
	for i := range maxNew {
		next := sampleToken(sampler, logits, out)
		out = append(out, next)
		if gc.Stop(next, sampler) || i == maxNew-1 {
			break
		}
		var err error
		logits, err = m.decode(ctx, st, next, true)
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

func (m *quantGemma4) Close() error {
	var first error
	closeWeight := func(w interface{ Close() error }) {
		if err := w.Close(); err != nil && first == nil {
			first = err
		}
	}
	for i := range m.layers {
		l := &m.layers[i]
		for _, w := range []*nn.QuantLinear{l.q, l.k, l.v, l.o} {
			if w != nil {
				closeWeight(w)
			}
		}
		closeWeight(&l.ffn)
		if r := l.routed; r != nil {
			for j := range r.experts {
				closeWeight(&r.experts[j])
			}
		}
	}
	closeWeight(m.output)
	return first
}
