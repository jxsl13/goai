package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/gptoss"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type quantGPTOSS struct {
	dim, context, heads, kvHeads, headDim, topK int
	eps, rotaryGain, expertScale                float32
	frequencies                                 [2][]float64
	embedding                                   gguf.QuantTensor
	finalNorm                                   []float32
	output                                      *nn.QuantLinear
	layers                                      []gptOSSLayer
}

type gptOSSLayer struct {
	q, k, v, out, router       *nn.QuantLinear
	qBias, kBias, vBias, oBias []float32
	routerBias, sinks          []float32
	attnNorm, ffnNorm          []float32
	experts                    []*nn.QuantSwiGLU
	gateBias, upBias, downBias []float32
	hidden, window             int
}

func loadQuantGPTOSS(raw *gguf.RawFileHandle) (*quantGPTOSS, error) {
	const prefix = "gpt-oss."
	cfg, err := llamaCfgFromGGUFMeta("gpt-oss", raw.Metadata)
	if err != nil {
		return nil, err
	}
	m := &quantGPTOSS{dim: cfg.Dim, context: cfg.Ctx, heads: cfg.Heads, kvHeads: cfg.KVHeads, eps: float32(cfg.Eps)}
	var experts, hidden, valueDim, window int
	for _, field := range []struct {
		name string
		dst  *int
	}{
		{"attention.key_length", &m.headDim}, {"attention.value_length", &valueDim},
		{"attention.sliding_window", &window}, {"expert_count", &experts},
		{"expert_used_count", &m.topK}, {"expert_feed_forward_length", &hidden},
	} {
		if *field.dst, err = metaPositiveInt(raw.Metadata, prefix+field.name); err != nil {
			return nil, err
		}
	}
	if m.headDim != valueDim || m.headDim < 2 || m.headDim%2 != 0 || m.heads%m.kvHeads != 0 ||
		m.heads > math.MaxInt/m.headDim || m.topK > experts || cfg.Layers > len(raw.Tensors) ||
		!(m.eps > 0) || math.IsInf(float64(m.eps), 0) || !(cfg.RopeBase > 0) || math.IsInf(cfg.RopeBase, 0) {
		return nil, fmt.Errorf("nlp: invalid GPT-OSS model geometry")
	}
	if rotary, err := metaOptionalPositiveInt(raw.Metadata, prefix+"rope.dimension_count", m.headDim); err != nil || rotary != m.headDim {
		return nil, fmt.Errorf("nlp: GPT-OSS requires full rotary heads: dimension %d: %v", rotary, err)
	}
	attrs := backend.RoPEAttrs{Base: cfg.RopeBase}
	m.rotaryGain = float32(metaFloat(raw.Metadata, prefix+"rope.scaling.attn_factor", 1))
	m.expertScale = float32(metaFloat(raw.Metadata, prefix+"expert_weights_scale", 1))
	if m.expertScale == 0 {
		m.expertScale = 1
	}
	if !(m.rotaryGain > 0) || math.IsInf(float64(m.rotaryGain), 0) ||
		!(m.expertScale > 0) || math.IsInf(float64(m.expertScale), 0) {
		return nil, fmt.Errorf("nlp: invalid GPT-OSS attention or expert scale")
	}
	switch kind := raw.Metadata[prefix+"rope.scaling.type"]; kind {
	case nil, "none":
	case "yarn":
		n, err := metaPositiveInt(raw.Metadata, prefix+"rope.scaling.original_context_length")
		if err != nil {
			return nil, err
		}
		attrs.YaRNOrigCtx = float64(n)
		attrs.YaRNScale = metaFloat(raw.Metadata, prefix+"rope.scaling.factor", math.NaN())
		attrs.YaRNBetaFast = metaFloat(raw.Metadata, prefix+"rope.scaling.yarn_beta_fast", 32)
		attrs.YaRNBetaSlow = metaFloat(raw.Metadata, prefix+"rope.scaling.yarn_beta_slow", 1)
		if !(attrs.YaRNScale >= 1 && attrs.YaRNScale <= math.MaxFloat32 &&
			attrs.YaRNBetaFast > attrs.YaRNBetaSlow && attrs.YaRNBetaSlow > 0 && attrs.YaRNBetaFast <= math.MaxFloat32) {
			return nil, fmt.Errorf("nlp: invalid GPT-OSS YaRN parameters")
		}
		m.rotaryGain *= float32(backend.YaRNAttnScale(attrs.YaRNScale))
	default:
		return nil, fmt.Errorf("nlp: unsupported GPT-OSS RoPE scaling %v", kind)
	}
	m.frequencies[0], _ = backend.RoPEFreqs(m.headDim, attrs)
	attrs.Base = metaFloat(raw.Metadata, prefix+"rope.freq_base_swa", cfg.RopeBase)
	if !(attrs.Base > 0) || math.IsInf(attrs.Base, 0) {
		return nil, fmt.Errorf("nlp: invalid GPT-OSS sliding-window rotary base")
	}
	m.frequencies[1], _ = backend.RoPEFreqs(m.headDim, attrs)
	windows, err := gptOSSWindows(raw.Metadata, cfg.Layers, window)
	if err != nil {
		return nil, err
	}
	m.embedding = raw.Tensors["token_embd.weight"]
	if len(m.embedding.Shape) != 2 || m.embedding.Shape[0] < 1 || m.embedding.Shape[1] != m.dim {
		return nil, fmt.Errorf("nlp: invalid GPT-OSS token embedding shape %v", m.embedding.Shape)
	}
	if err := m.embedding.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: GPT-OSS token embeddings: %w", err)
	}
	if m.output, err = gptOSSLinear(raw.Tensors, "output.weight", m.embedding.Shape[0], m.dim); err != nil {
		return nil, err
	}
	if m.finalNorm, err = gptOSSFloats(raw.Tensors, "output_norm.weight", m.dim); err != nil {
		return nil, err
	}
	m.layers = make([]gptOSSLayer, cfg.Layers)
	for i, w := range windows {
		if err := m.loadLayer(raw.Tensors, i, experts, hidden, w); err != nil {
			_ = m.Close()
			return nil, err
		}
	}
	return m, nil
}

func gptOSSWindows(meta map[string]any, layers, window int) ([]int, error) {
	windows := make([]int, layers)
	const key = "gpt-oss.attention.sliding_window_pattern"
	if flags, ok := meta[key].([]any); ok {
		if len(flags) != layers {
			return nil, fmt.Errorf("nlp: GPT-OSS sliding-window pattern length %d, want %d", len(flags), layers)
		}
		for i, flag := range flags {
			sliding, ok := flag.(bool)
			if !ok {
				return nil, fmt.Errorf("nlp: invalid GPT-OSS sliding-window flag at layer %d", i)
			}
			if sliding {
				windows[i] = window
			}
		}
		return windows, nil
	}
	period := 2
	if _, ok := meta[key]; ok {
		var err error
		period, err = metaInt(meta, key)
		if err != nil || period < 0 {
			return nil, fmt.Errorf("nlp: invalid GPT-OSS sliding-window period")
		}
	}
	for i := range windows {
		if period == 0 || i%period < period-1 {
			windows[i] = window
		}
	}
	return windows, nil
}

func gptOSSLinear(weights map[string]gguf.QuantTensor, name string, out, in int) (*nn.QuantLinear, error) {
	q := weights[name]
	if !slices.Equal(q.Shape, tensor.Shape{out, in}) {
		return nil, fmt.Errorf("nlp: GPT-OSS %s shape %v, want [%d %d]", name, q.Shape, out, in)
	}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: GPT-OSS %s: %w", name, err)
	}
	return &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: in, Out: out}, nil
}

func gptOSSFloats(weights map[string]gguf.QuantTensor, name string, shape ...int) ([]float32, error) {
	q := weights[name]
	if !slices.Equal(q.Shape, shape) {
		return nil, fmt.Errorf("nlp: GPT-OSS %s shape %v, want %v", name, q.Shape, shape)
	}
	t, err := q.Dequantize()
	if err != nil {
		return nil, fmt.Errorf("nlp: GPT-OSS %s: %w", name, err)
	}
	return t.Cast(tensor.F32).Storage().F32(), nil
}

func (m *quantGPTOSS) loadLayer(weights map[string]gguf.QuantTensor, i, experts, hidden, window int) error {
	layer := &m.layers[i]
	layer.hidden, layer.window = hidden, window
	prefix := fmt.Sprintf("blk.%d.", i)
	qWidth, kvWidth := m.heads*m.headDim, m.kvHeads*m.headDim
	for _, field := range []struct {
		name    string
		dst     **nn.QuantLinear
		out, in int
	}{
		{"attn_q.weight", &layer.q, qWidth, m.dim},
		{"attn_k.weight", &layer.k, kvWidth, m.dim},
		{"attn_v.weight", &layer.v, kvWidth, m.dim},
		{"attn_output.weight", &layer.out, m.dim, qWidth},
		{"ffn_gate_inp.weight", &layer.router, experts, m.dim},
	} {
		var err error
		if *field.dst, err = gptOSSLinear(weights, prefix+field.name, field.out, field.in); err != nil {
			return err
		}
	}
	for _, field := range []struct {
		name string
		dst  *[]float32
		size int
	}{
		{"attn_norm.weight", &layer.attnNorm, m.dim}, {"post_attention_norm.weight", &layer.ffnNorm, m.dim},
		{"attn_q.bias", &layer.qBias, qWidth}, {"attn_k.bias", &layer.kBias, kvWidth}, {"attn_v.bias", &layer.vBias, kvWidth},
		{"attn_output.bias", &layer.oBias, m.dim}, {"attn_sinks.weight", &layer.sinks, m.heads},
		{"ffn_gate_inp.bias", &layer.routerBias, experts},
	} {
		var err error
		if *field.dst, err = gptOSSFloats(weights, prefix+field.name, field.size); err != nil {
			return err
		}
	}
	for _, field := range []struct {
		name string
		dst  *[]float32
		size int
	}{
		{"ffn_gate_exps.bias", &layer.gateBias, hidden}, {"ffn_up_exps.bias", &layer.upBias, hidden},
		{"ffn_down_exps.bias", &layer.downBias, m.dim},
	} {
		var err error
		if *field.dst, err = gptOSSFloats(weights, prefix+field.name, experts, field.size); err != nil {
			return err
		}
	}
	var banks [3]gguf.QuantTensor
	for j, name := range expertWeightNames {
		banks[j] = weights[prefix+name]
		if len(banks[j].Shape) != 3 || banks[j].Shape[0] != experts {
			return fmt.Errorf("nlp: GPT-OSS %s%s has shape %v, want %d expert matrices", prefix, name, banks[j].Shape, experts)
		}
	}
	var err error
	layer.experts, err = loadFusedExperts(prefix, banks, m.dim, hidden, true)
	return err
}

type gptOSSCache struct {
	key, value []float32
}

func gptOSSRow(x []float32) *tensor.Tensor {
	return tensor.WrapFloat32(tensor.Shape{1, len(x)}, x)
}

func gptOSSProject(ctx *backend.Context, w *nn.QuantLinear, row, bias []float32) ([]float32, error) {
	t, err := w.Forward(ctx, gptOSSRow(row))
	if err != nil {
		return nil, err
	}
	out := t.Storage().F32()[t.Offset():][:t.Numel()]
	for i, b := range bias {
		out[i] += b
	}
	return out, nil
}

func (m *quantGPTOSS) attention(cache *gptOSSCache, layer *gptOSSLayer, pos int, q, k, v []float32) []float32 {
	window := layer.window
	if window == 0 {
		window = m.context
	}
	kvWidth := len(k)
	at := (pos % window) * kvWidth
	if at == len(cache.key) {
		cache.key = append(cache.key, k...)
		cache.value = append(cache.value, v...)
	} else {
		copy(cache.key[at:][:kvWidth], k)
		copy(cache.value[at:][:kvWidth], v)
	}
	out := make([]float32, len(q))
	n := min(pos+1, window)
	scores := make([]float32, n)
	scale := float32(1 / math.Sqrt(float64(m.headDim)))
	for head := range m.heads {
		dst := out[head*m.headDim:][:m.headDim]
		query := q[head*m.headDim:][:m.headDim]
		band := head / (m.heads / m.kvHeads) * m.headDim
		peak := layer.sinks[head]
		for row := range scores {
			var dot float32
			keys := cache.key[row*kvWidth+band:][:m.headDim]
			for i, value := range keys {
				dot += query[i] * value
			}
			scores[row] = dot * scale
			peak = max(peak, scores[row])
		}
		total := math.Exp(float64(layer.sinks[head] - peak))
		for row, score := range scores {
			weight := math.Exp(float64(score - peak))
			total += weight
			for i, value := range cache.value[row*kvWidth+band:][:m.headDim] {
				dst[i] += float32(weight) * value
			}
		}
		for i := range dst {
			dst[i] *= float32(1 / total)
		}
	}
	return out
}

func (m *quantGPTOSS) routed(ctx *backend.Context, layer *gptOSSLayer, input, residual []float32) error {
	router, err := gptOSSProject(ctx, layer.router, input, layer.routerBias)
	if err != nil {
		return err
	}
	logits := make([]float64, len(router))
	for i, v := range router {
		logits[i] = float64(v)
	}
	ids, weights := nn.TopKGating(logits, m.topK)
	out := make([]float32, m.dim)
	for index, id := range ids {
		expert := layer.experts[id]
		offset := id * layer.hidden
		gate, err := gptOSSProject(ctx, expert.Gate, input, layer.gateBias[offset:][:layer.hidden])
		if err != nil {
			return err
		}
		up, err := gptOSSProject(ctx, expert.Up, input, layer.upBias[offset:][:layer.hidden])
		if err != nil {
			return err
		}
		for i, value := range gate {
			a := min(value, 7)
			b := max(-7, min(7, up[i]))
			gate[i] = (a / (1 + float32(math.Exp(float64(-1.702*a))))) * (b + 1)
		}
		down, err := gptOSSProject(ctx, expert.Down, gate, layer.downBias[id*m.dim:][:m.dim])
		if err != nil {
			return err
		}
		for i, value := range down {
			out[i] += (float32(weights[index]) * m.expertScale) * value
		}
	}
	for i := range residual {
		residual[i] += out[i]
	}
	return nil
}

func (m *quantGPTOSS) decode(ctx *backend.Context, cache []gptOSSCache, token, pos int, logits bool) (*tensor.Tensor, error) {
	state, normed := make([]float32, m.dim), make([]float32, m.dim)
	if err := m.embedding.GatherRowsF32(state, []int{token}); err != nil {
		return nil, err
	}
	var phases [2]rotaryPhase
	phases[0].set(m.frequencies[0], pos)
	phases[1].set(m.frequencies[1], pos)
	for i, layer := range m.layers {
		rmsNormInto(normed, state, layer.attnNorm, m.eps)
		k, err := gptOSSProject(ctx, layer.k, normed, layer.kBias)
		if err != nil {
			return nil, err
		}
		v, err := gptOSSProject(ctx, layer.v, normed, layer.vBias)
		if err != nil {
			return nil, err
		}
		q, err := gptOSSProject(ctx, layer.q, normed, layer.qBias)
		if err != nil {
			return nil, err
		}
		phase := phases[0]
		if layer.window != 0 {
			phase = phases[1]
		}
		for _, x := range [][]float32{q, k} {
			for j := 0; j < len(x); j += m.headDim {
				phase.rotateHead(x[j:][:m.headDim])
			}
			for j := range x {
				x[j] *= m.rotaryGain
			}
		}
		attn, err := gptOSSProject(ctx, layer.out, m.attention(&cache[i], &layer, pos, q, k, v), layer.oBias)
		if err != nil {
			return nil, err
		}
		for j := range state {
			state[j] += attn[j]
		}
		rmsNormInto(normed, state, layer.ffnNorm, m.eps)
		if err := m.routed(ctx, &layer, normed, state); err != nil {
			return nil, err
		}
	}
	if !logits {
		return nil, nil
	}
	rmsNormInto(normed, state, m.finalNorm, m.eps)
	return m.output.Forward(ctx, gptOSSRow(normed))
}

func (m *quantGPTOSS) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 || len(prompt) > m.context {
		return nil, fmt.Errorf("nlp: GPT-OSS prompt length must be in [1,%d]", m.context)
	}
	for _, token := range prompt {
		if uint(token) >= uint(m.embedding.Shape[0]) {
			return nil, fmt.Errorf("nlp: GPT-OSS prompt token %d outside vocabulary of %d", token, m.embedding.Shape[0])
		}
	}
	out := slices.Clone(prompt)
	maxNew = min(maxNew, m.context-len(prompt))
	if maxNew <= 0 {
		return out, nil
	}
	gc := generation.Resolve(opts)
	ctx := NewQuantProjectionContext(m.output)
	if gc.Backend != nil {
		ctx = ctx.WithBackend(gc.Backend)
	}
	cache := make([]gptOSSCache, len(m.layers))
	for i, token := range prompt[:len(prompt)-1] {
		if _, err := m.decode(ctx, cache, token, i, false); err != nil {
			return nil, err
		}
	}
	for range maxNew {
		last := len(out) - 1
		logits, err := m.decode(ctx, cache, out[last], last, true)
		if err != nil {
			return nil, err
		}
		next := sampleToken(sampler, logits, out)
		out = append(out, next)
		if gc.Stop(next, sampler) {
			break
		}
	}
	return out, nil
}

func (m *quantGPTOSS) Close() error {
	err := m.output.Close()
	for _, layer := range m.layers {
		for _, w := range []*nn.QuantLinear{layer.q, layer.k, layer.v, layer.out, layer.router} {
			if w != nil {
				if closeErr := w.Close(); err == nil {
					err = closeErr
				}
			}
		}
		for _, expert := range layer.experts {
			if closeErr := expert.Close(); err == nil {
				err = closeErr
			}
		}
	}
	return err
}

// GPTOSSWeights borrows the validated checkpoint weights for device upload.
func (m *quantGPTOSS) GPTOSSWeights() gptoss.Weights {
	weights := gptoss.Weights{
		Dim: m.dim, Context: m.context, Heads: m.heads, KVHeads: m.kvHeads, HeadDim: m.headDim, TopK: m.topK,
		Epsilon: m.eps, RotaryGain: m.rotaryGain, ExpertScale: m.expertScale, Frequencies: m.frequencies,
		Embedding: m.embedding, FinalNorm: m.finalNorm, Output: m.output, Layers: make([]gptoss.Layer, len(m.layers)),
	}
	for i, l := range m.layers {
		weights.Layers[i] = gptoss.Layer{
			Query: l.q, Key: l.k, Value: l.v, Output: l.out,
			QueryBias: l.qBias, KeyBias: l.kBias, ValueBias: l.vBias, OutputBias: l.oBias,
			AttentionNorm: l.attnNorm, FFNNorm: l.ffnNorm, Sinks: l.sinks, RouterBias: l.routerBias,
			GateBias: l.gateBias, UpBias: l.upBias, DownBias: l.downBias,
			Experts: l.experts, Hidden: l.hidden, Window: l.window,
		}
	}
	return weights
}
