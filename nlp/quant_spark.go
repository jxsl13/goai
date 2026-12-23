package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/spark"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type quantSpark struct {
	context, dim, headDim int
	embedding             gguf.QuantTensor
	norm                  *nn.RMSNorm
	output                *nn.QuantLinear
	layers                []sparkLayer
}

type sparkLayer struct {
	heads, kvHeads, window int
	inv                    []float64
	qkv                    *nn.QuantLinear
	q, k, v                *nn.QuantLinear
	qkvBias                [3]*tensor.Tensor
	qkvPackedBias          *tensor.Tensor
	gate, out              *nn.QuantLinear
	attentionNorm, ffnNorm *nn.RMSNorm
	ffn                    QuantGeGLU
}

type sparkWeights map[string]gguf.QuantTensor

func (weights sparkWeights) projection(name string, out, in int) (*nn.QuantLinear, error) {
	q := weights[name]
	if !slices.Equal(q.Shape, tensor.Shape{out, in}) {
		return nil, fmt.Errorf("nlp: Spark %s shape %v, want [%d %d]", name, q.Shape, out, in)
	}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: Spark %s: %w", name, err)
	}
	return &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: in, Out: out}, nil
}

func (weights sparkWeights) vector(name string, size int, required bool) (*tensor.Tensor, error) {
	q, ok := weights[name]
	if !required && !ok {
		return nil, nil
	}
	if !slices.Equal(q.Shape, tensor.Shape{size}) {
		return nil, fmt.Errorf("nlp: Spark %s shape %v, want [%d]", name, q.Shape, size)
	}
	x, err := q.Dequantize()
	if err != nil {
		return nil, fmt.Errorf("nlp: Spark %s: %w", name, err)
	}
	return x.Cast(tensor.F32), nil
}

func sparkHeadCounts(meta map[string]any, key string, layers int) ([]int, error) {
	counts := make([]int, layers)
	if values, ok := meta[key].([]any); ok {
		if len(values) != layers {
			return nil, fmt.Errorf("nlp: Spark %s contains %d values, want %d", key, len(values), layers)
		}
		for i, value := range values {
			var err error
			counts[i], err = metaPositiveInt(map[string]any{key: value}, key)
			if err != nil {
				return nil, err
			}
		}
	} else {
		count, err := metaPositiveInt(meta, key)
		if err != nil {
			return nil, err
		}
		for i := range counts {
			counts[i] = count
		}
	}
	return counts, nil
}

func loadQuantSpark(raw *gguf.RawFileHandle) (*quantSpark, error) {
	const prefix = "spark2_5."
	meta := raw.Metadata
	var m quantSpark
	var layers, hidden, valueWidth, localWindow int
	for _, field := range []struct {
		name string
		dst  *int
	}{
		{"context_length", &m.context}, {"embedding_length", &m.dim}, {"block_count", &layers},
		{"feed_forward_length", &hidden}, {"attention.key_length", &m.headDim},
		{"attention.value_length", &valueWidth}, {"attention.sliding_window", &localWindow},
	} {
		var err error
		if *field.dst, err = metaPositiveInt(meta, prefix+field.name); err != nil {
			return nil, err
		}
	}
	if layers > len(raw.Tensors) || m.headDim != valueWidth || m.headDim > math.MaxInt/3 || m.headDim%2 != 0 {
		return nil, fmt.Errorf("nlp: invalid Spark layer or attention geometry")
	}
	eps := metaFloat(meta, prefix+"attention.layer_norm_rms_epsilon", math.NaN())
	if !(eps > 0) || eps > math.MaxFloat32 {
		return nil, fmt.Errorf("nlp: invalid Spark normalization epsilon")
	}
	pattern, ok := meta[prefix+"attention.sliding_window_pattern"].([]any)
	if !ok || len(pattern) != layers {
		return nil, fmt.Errorf("nlp: Spark requires one sliding-window flag per layer")
	}
	heads, err := sparkHeadCounts(meta, prefix+"attention.head_count", layers)
	if err != nil {
		return nil, err
	}
	kvHeads, err := sparkHeadCounts(meta, prefix+"attention.head_count_kv", layers)
	if err != nil {
		return nil, err
	}
	globalRotary, err := metaOptionalPositiveInt(meta, prefix+"rope.dimension_count", m.headDim)
	if err != nil {
		return nil, err
	}
	localRotary, err := metaOptionalPositiveInt(meta, prefix+"rope.dimension_count_swa", globalRotary)
	if err != nil {
		return nil, err
	}
	globalBase := metaFloat(meta, prefix+"rope.freq_base", 10000)
	localBase := metaFloat(meta, prefix+"rope.freq_base_swa", globalBase)
	var frequencies [2][]float64
	for j, width := range []int{globalRotary, localRotary} {
		base := [2]float64{globalBase, localBase}[j]
		if width > m.headDim || width < 2 || width%2 != 0 || !(base > 0) || math.IsInf(base, 0) {
			return nil, fmt.Errorf("nlp: invalid Spark rotary geometry")
		}
		profile := backend.RoPEProfile{Channels: width}
		frequencies[j], _, err = profile.Frequencies(m.headDim, base)
		if err != nil {
			return nil, err
		}
	}
	weights := sparkWeights(raw.Tensors)
	m.embedding = weights["token_embd.weight"]
	if len(m.embedding.Shape) != 2 || m.embedding.Shape[0] < 1 || m.embedding.Shape[1] != m.dim {
		return nil, fmt.Errorf("nlp: invalid Spark embedding shape %v", m.embedding.Shape)
	}
	if err := m.embedding.GatherRowsF32(nil, nil); err != nil {
		return nil, err
	}
	name := "output.weight"
	if _, ok := weights[name]; !ok {
		name = "token_embd.weight"
	}
	if m.output, err = weights.projection(name, m.embedding.Shape[0], m.dim); err != nil {
		return nil, err
	}
	gain, err := weights.vector("output_norm.weight", m.dim, true)
	if err != nil {
		return nil, err
	}
	m.norm = &nn.RMSNorm{Gamma: gain, Eps: eps}
	m.layers = make([]sparkLayer, layers)
	for i, flag := range pattern {
		local, ok := flag.(bool)
		if !ok || heads[i]%kvHeads[i] != 0 || heads[i] > math.MaxInt/(3*m.headDim) {
			return nil, fmt.Errorf("nlp: invalid Spark attention geometry at layer %d", i)
		}
		l := &m.layers[i]
		l.heads, l.kvHeads, l.inv = heads[i], kvHeads[i], frequencies[0]
		if local {
			l.window, l.inv = localWindow, frequencies[1]
		}
		if err := weights.loadLayer(l, i, m.dim, m.headDim, hidden, eps); err != nil {
			return nil, err
		}
	}
	return &m, nil
}

func (weights sparkWeights) loadLayer(l *sparkLayer, index, dim, width, hidden int, eps float64) error {
	p := fmt.Sprintf("blk.%d.", index)
	q, kv := l.heads*width, l.kvHeads*width
	var err error
	if _, ok := weights[p+"attn_qkv.weight"]; ok {
		if l.qkv, err = weights.projection(p+"attn_qkv.weight", q+2*kv, dim); err != nil {
			return err
		}
		if l.qkvPackedBias, err = weights.vector(p+"attn_qkv.bias", q+2*kv, false); err != nil {
			return err
		}
	} else {
		dst := [...]**nn.QuantLinear{&l.q, &l.k, &l.v}
		for i, name := range []string{"attn_q", "attn_k", "attn_v"} {
			out := [3]int{q, kv, kv}[i]
			if *dst[i], err = weights.projection(p+name+".weight", out, dim); err != nil {
				return err
			}
			if l.qkvBias[i], err = weights.vector(p+name+".bias", out, false); err != nil {
				return err
			}
		}
	}
	for _, f := range []struct {
		name    string
		dst     **nn.QuantLinear
		out, in int
	}{
		{"attn_gate.weight", &l.gate, l.heads, dim},
		{"attn_output.weight", &l.out, dim, q},
		{"ffn_gate.weight", &l.ffn.Gate, hidden, dim},
		{"ffn_up.weight", &l.ffn.Up, hidden, dim},
		{"ffn_down.weight", &l.ffn.Down, dim, hidden},
	} {
		if *f.dst, err = weights.projection(p+f.name, f.out, f.in); err != nil {
			return err
		}
	}
	attn, err := weights.vector(p+"attn_norm.weight", dim, true)
	if err != nil {
		return err
	}
	ffn, err := weights.vector(p+"ffn_norm.weight", dim, true)
	if err != nil {
		return err
	}
	l.attentionNorm = &nn.RMSNorm{Gamma: attn, Eps: eps}
	l.ffnNorm = &nn.RMSNorm{Gamma: ffn, Eps: eps}
	return nil
}

type sparkCache struct {
	kv       LlamaCache
	position int
	phase    rotaryPhase
	work     nn.QuantProjectionWorkspace
}

func (l *sparkLayer) projectQKV(ctx *backend.Context, x *tensor.Tensor, width int, work *nn.QuantProjectionWorkspace) (q, k, v *tensor.Tensor, err error) {
	if l.qkv == nil {
		block := QuantBlock{Wq: l.q, Wk: l.k, Wv: l.v, Bq: l.qkvBias[0], Bk: l.qkvBias[1], Bv: l.qkvBias[2]}
		if q, k, v, err = quantAttentionProjections(ctx, &block, x, l.heads, l.kvHeads, work); err != nil {
			return nil, nil, nil, err
		}
		return prepareQuantQKV(ctx, &block, q, k, v, l.heads, l.kvHeads)
	}
	packed, err := work.Project(ctx, l.qkv, x)
	if err != nil {
		return nil, nil, nil, err
	}
	if l.qkvPackedBias != nil {
		if packed, err = exec1(ctx, backend.OpAddBias, nil, packed, l.qkvPackedBias); err != nil {
			return nil, nil, nil, err
		}
	}
	qWidth, kvWidth := l.heads*width, l.kvHeads*width
	q, _ = packed.Slice(1, 0, qWidth)
	k, _ = packed.Slice(1, qWidth, qWidth+kvWidth)
	v, _ = packed.Slice(1, qWidth+kvWidth, qWidth+2*kvWidth)
	return q, k, v, nil
}

func (m *quantSpark) attention(ctx *backend.Context, cache *sparkCache, l *sparkLayer, index int, x *tensor.Tensor) (*tensor.Tensor, error) {
	q, k, v, err := l.projectQKV(ctx, x, m.headDim, &cache.work)
	if err != nil {
		return nil, err
	}
	q, k, v = q.Contiguous(), k.Contiguous(), v.Contiguous()
	rotateAttentionHeads(q, k, m.headDim, l.inv, cache.position, &cache.phase)
	s := &cache.kv
	keys, values := s.bufs.appendKV(s.K, s.V, index, k, v)
	y, err := exec3(ctx, backend.OpMHA,
		backend.AttnAttrs{Heads: l.heads, KVHeads: l.kvHeads, Causal: true, Window: l.window}, q, keys, values)
	if err != nil {
		return nil, err
	}
	if l.window > 0 && keys.Shape()[0] >= l.window {
		start := keys.Shape()[0] - l.window + 1
		keys, _ = keys.Slice(0, start, keys.Shape()[0])
		values, _ = values.Slice(0, start, values.Shape()[0])
	}
	s.K[index], s.V[index] = keys, values
	gate, err := l.gate.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	y = y.Contiguous()
	sigmoidAttentionHeads(y, gate, m.headDim)
	return l.out.Forward(ctx, y)
}

func (m *quantSpark) forward(ctx *backend.Context, cache *sparkCache, tokens []int, lastOnly bool) (*tensor.Tensor, error) {
	x := tensor.New(tensor.F32, tensor.Shape{len(tokens), m.dim})
	if err := m.embedding.GatherRowsF32(x.Storage().F32(), tokens); err != nil {
		return nil, err
	}
	reuse := canReuseQuantBuffers(ctx)
	normScratch := newQuantNormScratch(x, reuse)
	for i, layer := range m.layers {
		in, err := quantRMSNorm(ctx, layer.attentionNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		y, err := m.attention(ctx, cache, &layer, i, in)
		if err != nil {
			return nil, err
		}
		if x, err = addQuantResidual(ctx, x, y, reuse); err != nil {
			return nil, err
		}
		in, err = quantRMSNorm(ctx, layer.ffnNorm, x, normScratch)
		if err != nil {
			return nil, err
		}
		ffn, err := quantGeGLUTanh(ctx, &layer.ffn, in)
		if err != nil {
			return nil, err
		}
		update := tensor.WrapFloat32(x.Shape(), ffn)
		if x, err = addQuantResidual(ctx, x, update, reuse); err != nil {
			return nil, err
		}
	}
	cache.position += len(tokens)
	if !lastOnly {
		return nil, nil
	}
	last, _ := x.Slice(0, len(tokens)-1, len(tokens))
	last, err := m.norm.Forward(ctx, last)
	if err != nil {
		return nil, err
	}
	return m.output.Forward(ctx, last)
}

func (m *quantSpark) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	vocab := m.embedding.Shape[0]
	if len(prompt) == 0 || len(prompt) > m.context {
		return nil, fmt.Errorf("nlp: Spark prompt length outside [1,%d]", m.context)
	}
	for _, token := range prompt {
		if uint(token) >= uint(vocab) {
			return nil, fmt.Errorf("nlp: Spark token %d outside vocabulary", token)
		}
	}
	out := slices.Clone(prompt)
	maxNew = min(maxNew, m.context-len(prompt))
	if maxNew <= 0 {
		return out, nil
	}
	options := generation.Resolve(opts)
	ctx := NewQuantProjectionContext(m.output)
	if options.Backend != nil {
		ctx = ctx.WithBackend(options.Backend)
	}
	cache := &sparkCache{kv: LlamaCache{K: make([]*tensor.Tensor, len(m.layers)), V: make([]*tensor.Tensor, len(m.layers))}}
	// Bound activation scratch and the sliding cache during a large prefill.
	const chunk = 512
	for len(prompt) > chunk {
		if _, err := m.forward(ctx, cache, prompt[:chunk], false); err != nil {
			return nil, err
		}
		prompt = prompt[chunk:]
	}
	for range maxNew {
		logits, err := m.forward(ctx, cache, prompt, true)
		if err != nil {
			return nil, err
		}
		next := sampleToken(sampler, logits, out)
		if uint(next) >= uint(vocab) {
			return nil, fmt.Errorf("nlp: Spark sampled token %d outside vocabulary", next)
		}
		out = append(out, next)
		if options.Stop(next, sampler) {
			break
		}
		prompt = out[len(out)-1:]
	}
	return out, nil
}

func (m *quantSpark) Close() error {
	err := m.output.Close()
	for _, l := range m.layers {
		for _, w := range []*nn.QuantLinear{l.qkv, l.q, l.k, l.v, l.gate, l.out, l.ffn.Gate, l.ffn.Up, l.ffn.Down} {
			if w != nil {
				if closeErr := w.Close(); err == nil {
					err = closeErr
				}
			}
		}
	}
	return err
}

// SparkWeights borrows the validated projections for device residency.
func (m *quantSpark) SparkWeights() spark.Weights {
	weights := spark.Weights{Context: m.context, Dim: m.dim, HeadDim: m.headDim, Embedding: m.embedding,
		Norm: m.norm, Output: m.output, Layers: make([]spark.Layer, len(m.layers))}
	for i, l := range m.layers {
		weights.Layers[i] = spark.Layer{
			Heads: l.heads, KVHeads: l.kvHeads, Window: l.window, Frequencies: l.inv,
			PackedQKV: l.qkv, Query: l.q, Key: l.k, Value: l.v, Gate: l.gate, Output: l.out,
			PackedBias: l.qkvPackedBias, SeparateBias: l.qkvBias, AttentionNorm: l.attentionNorm, FFNNorm: l.ffnNorm,
			FFN: [3]*nn.QuantLinear{l.ffn.Gate, l.ffn.Up, l.ffn.Down},
		}
	}
	return weights
}
