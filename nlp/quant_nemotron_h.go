package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/nemotronh"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Short final batches need native partial tiles to beat separate decode.
var nemotronMinCPUBatch = 4

type quantNemotronH struct {
	context, dim, headDim int
	cpuChunk              int
	embedding             gguf.QuantTensor
	head                  *nn.QuantLinear
	norm                  *nn.RMSNorm
	layers                []nemotronHLayer
}

type nemotronHLayer struct {
	norm      *nn.RMSNorm
	mixer     *QuantMamba2Mixer
	attention *nemotronHAttention
	ffn       *nemotronHFFN
	moe       *nemotronHMoE
}

type nemotronHAttention struct {
	heads, kvHeads int
	qkv            QuantBlock
	packed         *nn.QuantLinear
	packedBias     *tensor.Tensor
	outBias        *tensor.Tensor
}

type nemotronHFFN struct {
	up, down         *nn.QuantLinear
	upBias, downBias *tensor.Tensor
}

type nemotronHMoE struct {
	router, latentDown, latentUp *nn.QuantLinear
	bias                         []float32
	experts                      []nemotronHFFN
	shared                       *nemotronHFFN
	topK                         int
	normalize                    bool
	scale                        float64
}

type nemotronHWeights map[string]gguf.QuantTensor

func nemotronHCounts(meta map[string]any, key string, layers int, fallback int) ([]int, error) {
	out := make([]int, layers)
	decode := func(value any) (int, error) {
		n, err := metaInt(map[string]any{key: value}, key)
		if err != nil || n < 0 {
			return 0, fmt.Errorf("nlp: invalid Nemotron-H %s value %v", key, value)
		}
		return n, nil
	}
	switch v := meta[key].(type) {
	case []any:
		if len(v) != layers {
			return nil, fmt.Errorf("nlp: Nemotron-H %s contains %d values, want %d", key, len(v), layers)
		}
		for i, value := range v {
			var err error
			if out[i], err = decode(value); err != nil {
				return nil, err
			}
		}
	case nil:
		for i := range out {
			out[i] = fallback
		}
	default:
		n, err := decode(v)
		if err != nil {
			return nil, err
		}
		for i := range out {
			out[i] = n
		}
	}
	return out, nil
}

func loadQuantNemotronH(raw *gguf.RawFileHandle) (*quantNemotronH, error) {
	meta, weights := raw.Metadata, nemotronHWeights(raw.Tensors)
	arch, _ := meta[ggufArch].(string)
	if arch != "nemotron_h" && arch != "nemotron_h_moe" {
		return nil, fmt.Errorf("nlp: expected Nemotron-H GGUF, got %q", arch)
	}
	prefix := arch + "."
	cfg, err := mamba2ConfigFromGGUF(meta, arch)
	if err != nil {
		return nil, err
	}
	if cfg.Layers > len(weights) || cfg.DModel > math.MaxInt32 || cfg.N > math.MaxInt32/cfg.Intermediate ||
		cfg.N > math.MaxInt32/cfg.NGroups/2 || cfg.Intermediate > math.MaxInt32-2*cfg.NGroups*cfg.N {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H mixer geometry")
	}
	m := &quantNemotronH{dim: cfg.DModel, cpuChunk: 256}
	if m.context, err = metaPositiveInt(meta, prefix+"context_length"); err != nil {
		return nil, err
	}
	if m.headDim, err = metaPositiveInt(meta, prefix+"attention.key_length"); err != nil {
		return nil, err
	}
	valueDim, err := metaOptionalPositiveInt(meta, prefix+"attention.value_length", m.headDim)
	if err != nil || valueDim != m.headDim {
		return nil, fmt.Errorf("nlp: incompatible Nemotron-H key/value widths")
	}
	if _, ok := meta[prefix+"attention.layer_norm_rms_epsilon"]; !ok {
		cfg.Eps = metaFloat(meta, prefix+"attention.layer_norm_epsilon", cfg.Eps)
	}
	if !(cfg.Eps > 0) || cfg.Eps > math.MaxFloat32 {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H RMS epsilon")
	}
	mixerCfg := cfg
	mixerCfg.Eps = metaFloat(meta, prefix+"ssm.norm_epsilon", cfg.Eps)
	if !(mixerCfg.Eps > 0) || mixerCfg.Eps > math.MaxFloat32 {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H SSM norm epsilon")
	}
	draft, err := nemotronHCounts(meta, prefix+"nextn_predict_layers", 1, 0)
	if err != nil || draft[0] >= cfg.Layers {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H target layer count")
	}
	type dimension struct {
		name     string
		dst      *[]int
		fallback int
	}
	var heads, kvHeads, ffn, expertFFN, used []int
	for _, f := range []dimension{
		{"attention.head_count", &heads, 0}, {"attention.head_count_kv", &kvHeads, 0},
		{"feed_forward_length", &ffn, 0}, {"expert_feed_forward_length", &expertFFN, 0},
		{"expert_used_count", &used, 0},
	} {
		if *f.dst, err = nemotronHCounts(meta, prefix+f.name, cfg.Layers, f.fallback); err != nil {
			return nil, err
		}
	}
	totalExperts, err := nemotronHCounts(meta, prefix+"expert_count", 1, 0)
	if err != nil {
		return nil, err
	}
	sharedWidth, err := nemotronHCounts(meta, prefix+"expert_shared_feed_forward_length", 1, 0)
	if err != nil {
		return nil, err
	}
	if group, err := nemotronHCounts(meta, prefix+"expert_group_count", 1, 1); err != nil || group[0] > 1 {
		return nil, fmt.Errorf("nlp: grouped Nemotron-H expert routing is unsupported")
	}
	latentSize, err := nemotronHCounts(meta, prefix+"expert_latent_length", 1, 0)
	if err != nil {
		return nil, err
	}
	scale := metaFloat(meta, prefix+"expert_weights_scale", 1)
	if scale == 0 {
		scale = 1
	}
	if !(scale > 0) || scale > math.MaxFloat32 {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H expert weight scale")
	}
	normalize, _ := meta[prefix+"expert_weights_norm"].(bool)
	m.embedding = weights["token_embd.weight"]
	if len(m.embedding.Shape) != 2 || m.embedding.Shape[0] < 1 || m.embedding.Shape[1] != m.dim {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H embedding shape %v", m.embedding.Shape)
	}
	if err := m.embedding.GatherRowsF32(nil, nil); err != nil {
		return nil, err
	}
	head := "output.weight"
	if _, ok := weights[head]; !ok {
		head = "token_embd.weight"
	}
	if m.head, err = weights.projection(head, m.embedding.Shape[0], m.dim); err != nil {
		return nil, err
	}
	if m.norm, err = mambaQuantRMS(weights, "output_norm.weight", cfg.Eps); err != nil {
		return nil, err
	}
	for i := 0; i < cfg.Layers-draft[0]; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		var layer nemotronHLayer
		if kvHeads[i] == 0 && ffn[i] == 0 {
			loaded, err := loadQuantMamba2Layer(mixerCfg, weights, i)
			if err != nil {
				return nil, err
			}
			loaded.Mixer.normGroups = cfg.NGroups
			layer.norm, layer.mixer = loaded.Norm, loaded.Mixer
			// The output normalization's epsilon need not equal the block input's.
			layer.norm.Eps = cfg.Eps
		} else {
			layer.norm, err = mambaQuantRMS(weights, p+"attn_norm.weight", cfg.Eps)
			if err != nil {
				return nil, err
			}
			switch {
			case ffn[i] == 0:
				if heads[i] < 1 || kvHeads[i] < 1 || heads[i]%kvHeads[i] != 0 || heads[i] > math.MaxInt32/3/m.headDim {
					return nil, fmt.Errorf("nlp: invalid Nemotron-H attention geometry in layer %d", i)
				}
				layer.attention, err = weights.attention(p, m.dim, m.headDim, heads[i], kvHeads[i])
			case totalExperts[0] == 0:
				layer.ffn, err = weights.ffn(p, m.dim, ffn[i], false)
			default:
				width := expertFFN[i]
				if width == 0 && used[i] > 0 {
					width = ffn[i] / used[i]
				}
				// Larger routed batches amortize reading the expert bank.
				m.cpuChunk = 512
				layer.moe, err = weights.experts(p, m.dim, width, latentSize[0], sharedWidth[0],
					totalExperts[0], used[i], normalize, scale)
			}
			if err != nil {
				return nil, err
			}
		}
		m.layers = append(m.layers, layer)
	}
	return m, nil
}

func (w nemotronHWeights) projection(name string, out, in int) (*nn.QuantLinear, error) {
	q, ok := w[name]
	if !ok || !slices.Equal(q.Shape, tensor.Shape{out, in}) {
		return nil, fmt.Errorf("nlp: Nemotron-H %s shape %v, want [%d %d]", name, q.Shape, out, in)
	}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: Nemotron-H %s: %w", name, err)
	}
	if !llamaProjectionSupported(q.GGType) {
		return nil, fmt.Errorf("nlp: Nemotron-H %s uses unsupported GGML type %d", name, q.GGType)
	}
	return &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: in, Out: out}, nil
}

func (w nemotronHWeights) bias(name string, width int) (*tensor.Tensor, error) {
	q, ok := w[name]
	if !ok {
		return nil, nil
	}
	if !slices.Equal(q.Shape, tensor.Shape{width}) {
		return nil, fmt.Errorf("nlp: Nemotron-H %s shape %v, want [%d]", name, q.Shape, width)
	}
	return mambaQuantFloat(w, name)
}

func (w nemotronHWeights) attention(p string, dim, width, heads, kvHeads int) (*nemotronHAttention, error) {
	m := &nemotronHAttention{heads: heads, kvHeads: kvHeads}
	q, kv := heads*width, kvHeads*width
	var err error
	if _, ok := w[p+"attn_qkv.weight"]; ok {
		if m.packed, err = w.projection(p+"attn_qkv.weight", q+2*kv, dim); err != nil {
			return nil, err
		}
		if m.packedBias, err = w.bias(p+"attn_qkv.bias", q+2*kv); err != nil {
			return nil, err
		}
	} else {
		for _, f := range []struct {
			name  string
			dst   **nn.QuantLinear
			bias  **tensor.Tensor
			width int
		}{
			{"attn_q", &m.qkv.Wq, &m.qkv.Bq, q},
			{"attn_k", &m.qkv.Wk, &m.qkv.Bk, kv},
			{"attn_v", &m.qkv.Wv, &m.qkv.Bv, kv},
		} {
			if *f.dst, err = w.projection(p+f.name+".weight", f.width, dim); err != nil {
				return nil, err
			}
			if *f.bias, err = w.bias(p+f.name+".bias", f.width); err != nil {
				return nil, err
			}
		}
	}
	if m.qkv.Wo, err = w.projection(p+"attn_output.weight", dim, q); err != nil {
		return nil, err
	}
	if m.outBias, err = w.bias(p+"attn_output.bias", dim); err != nil {
		return nil, err
	}
	return m, nil
}

func (w nemotronHWeights) ffn(p string, dim, hidden int, shared bool) (*nemotronHFFN, error) {
	suffix := ""
	if shared {
		suffix = "_shexp"
	}
	m := new(nemotronHFFN)
	var err error
	if m.up, err = w.projection(p+"ffn_up"+suffix+".weight", hidden, dim); err != nil {
		return nil, err
	}
	if m.down, err = w.projection(p+"ffn_down"+suffix+".weight", dim, hidden); err != nil {
		return nil, err
	}
	if m.upBias, err = w.bias(p+"ffn_up"+suffix+".bias", hidden); err != nil {
		return nil, err
	}
	if m.downBias, err = w.bias(p+"ffn_down"+suffix+".bias", dim); err != nil {
		return nil, err
	}
	return m, nil
}

func (w nemotronHWeights) experts(p string, dim, hidden, latent, shared, count, used int, normalize bool, scale float64) (*nemotronHMoE, error) {
	up, down := w[p+"ffn_up_exps.weight"], w[p+"ffn_down_exps.weight"]
	if len(up.Shape) != 3 || up.Shape[0] < 1 || up.Shape[0] > count || hidden < 1 || used < 1 || used > up.Shape[0] {
		return nil, fmt.Errorf("nlp: invalid Nemotron-H %sexpert geometry", p)
	}
	count = up.Shape[0]
	projectionDim := dim
	if latent != 0 {
		projectionDim = latent
	} else if q := w[p+"ffn_latent_down.weight"]; len(q.Shape) == 2 {
		projectionDim = q.Shape[0]
	}
	if !slices.Equal(up.Shape, tensor.Shape{count, hidden, projectionDim}) ||
		!slices.Equal(down.Shape, tensor.Shape{count, projectionDim, hidden}) {
		return nil, fmt.Errorf("nlp: incompatible Nemotron-H %sexpert bank shapes %v and %v", p, up.Shape, down.Shape)
	}
	u, err := splitQuantizedMatrices(up)
	if err != nil {
		return nil, err
	}
	d, err := splitQuantizedMatrices(down)
	if err != nil {
		return nil, err
	}
	m := &nemotronHMoE{topK: used, normalize: normalize, scale: scale, experts: make([]nemotronHFFN, count)}
	if m.router, err = w.projection(p+"ffn_gate_inp.weight", count, dim); err != nil {
		return nil, err
	}
	bias, err := w.bias(p+"exp_probs_b.bias", count)
	if err != nil {
		return nil, err
	}
	if bias == nil {
		return nil, fmt.Errorf("nlp: Nemotron-H %sexpert selection bias is missing", p)
	}
	m.bias = bias.Storage().F32()
	if projectionDim != dim {
		if m.latentDown, err = w.projection(p+"ffn_latent_down.weight", projectionDim, dim); err != nil {
			return nil, err
		}
		if m.latentUp, err = w.projection(p+"ffn_latent_up.weight", dim, projectionDim); err != nil {
			return nil, err
		}
	}
	for i := range m.experts {
		m.experts[i] = nemotronHFFN{up: u.linear(i, true), down: d.linear(i, true)}
	}
	if shared > 0 {
		if m.shared, err = w.ffn(p, dim, shared, true); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func nemotronHBias(ctx *backend.Context, x, bias *tensor.Tensor) (*tensor.Tensor, error) {
	if bias == nil {
		return x, nil
	}
	return exec2(ctx, backend.OpAddBias, nil, x, bias)
}

func (l *nemotronHFFN) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	y, err := l.up.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	if y, err = nemotronHBias(ctx, y, l.upBias); err != nil {
		return nil, err
	}
	y = y.Contiguous()
	values := y.Storage().F32()[y.Offset():][:y.Numel()]
	for i, v := range values {
		x := max(v, 0)
		values[i] = x * x
	}
	if y, err = l.down.Forward(ctx, y); err != nil {
		return nil, err
	}
	return nemotronHBias(ctx, y, l.downBias)
}

func (m *nemotronHMoE) forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	logits, err := m.router.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	input := x
	if m.latentDown != nil {
		if input, err = m.latentDown.Forward(ctx, x); err != nil {
			return nil, err
		}
	}
	out := tensor.New(tensor.F32, input.Shape())
	if x.Shape()[0] == 1 {
		ids, weights := routeWithSelectionBias(rowLogits(logits), m.bias, m.topK, true, m.normalize, m.scale)
		sum := out.Storage().F32()
		for i, id := range ids {
			y, err := m.experts[id].forward(ctx, input)
			if err != nil {
				return nil, err
			}
			y = y.Contiguous()
			for j, v := range y.Storage().F32()[:y.Numel()] {
				sum[j] += float32(weights[i]) * v
			}
		}
	} else if err := m.prefill(ctx, input, logits, out); err != nil {
		return nil, err
	}
	if m.latentUp != nil {
		if out, err = m.latentUp.Forward(ctx, out); err != nil {
			return nil, err
		}
	}
	if m.shared == nil {
		return out, nil
	}
	shared, err := m.shared.forward(ctx, x)
	if err != nil {
		return nil, err
	}
	return exec2(ctx, backend.OpAdd, nil, out, shared)
}

// Group the two projections by expert, then accumulate in each token's
// original top-k order. Each slot references a row of its expert output.
func (m *nemotronHMoE) prefill(ctx *backend.Context, input, logits, out *tensor.Tensor) error {
	rows, width := input.Shape()[0], input.Shape()[1]
	routes := make([][]int, len(m.experts))
	weights := make([]float32, rows*m.topK)
	for row, score := range rows2D(logits) {
		ids, w := routeWithSelectionBias(score, m.bias, m.topK, true, m.normalize, m.scale)
		for rank, id := range ids {
			slot := row*m.topK + rank
			routes[id] = append(routes[id], slot)
			weights[slot] = float32(w[rank])
		}
	}
	src := input.Contiguous().Storage().F32()
	results := make([][]float32, len(weights))
	errs := make([]error, len(routes))
	// Run independent experts concurrently on the CPU. Each worker
	// reuses a buffer sized to its busiest expert. Slots have one writer
	// and the final weighted sum retains the router's rank order.
	work := 0
	if ctx != nil && ctx.Recorder == nil && !ctx.HasOpBackendOverrides() {
		if cpu, ok := backend.Get(backend.CPU); ok && ctx.Backend == cpu {
			work = len(weights) * width
		}
	}
	// Each projection can also fan out internally. Bound the number
	// of concurrent batches and their live intermediate tensors.
	groups := min(len(routes), 12)
	parallelChunks(groups, work, func(first, last int) {
		lo, hi := first*len(routes)/groups, last*len(routes)/groups
		peak := 0
		for _, slots := range routes[lo:hi] {
			peak = max(peak, len(slots))
		}
		packed := make([]float32, peak*width)
		for id := lo; id < hi; id++ {
			slots := routes[id]
			if len(slots) == 0 {
				continue
			}
			for i, slot := range slots {
				start := slot / m.topK * width
				copy(packed[i*width:], src[start:start+width])
			}
			batch := tensor.WrapFloat32(tensor.Shape{len(slots), width}, packed[:len(slots)*width])
			y, err := m.experts[id].forward(ctx, batch)
			if err != nil {
				errs[id] = err
				return
			}
			values := y.Contiguous().Storage().F32()
			for i, slot := range slots {
				results[slot] = values[i*width:][:width]
			}
		}
	})
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	dst := out.Storage().F32()
	for slot, values := range results {
		sum := dst[slot/m.topK*width:][:width]
		for j, v := range values {
			sum[j] += weights[slot] * v
		}
	}
	return nil
}

func (l *nemotronHAttention) project(ctx *backend.Context, x *tensor.Tensor, width int, work *nn.QuantProjectionWorkspace) (q, k, v *tensor.Tensor, err error) {
	if l.packed == nil {
		q, k, v, err = quantAttentionProjections(ctx, &l.qkv, x, l.heads, l.kvHeads, work)
		if err != nil {
			return nil, nil, nil, err
		}
		return prepareQuantQKV(ctx, &l.qkv, q, k, v, l.heads, l.kvHeads)
	}
	packed, err := work.Project(ctx, l.packed, x)
	if err != nil {
		return nil, nil, nil, err
	}
	if packed, err = nemotronHBias(ctx, packed, l.packedBias); err != nil {
		return nil, nil, nil, err
	}
	qDim, kvDim := l.heads*width, l.kvHeads*width
	q, _ = packed.Slice(1, 0, qDim)
	k, _ = packed.Slice(1, qDim, qDim+kvDim)
	v, _ = packed.Slice(1, qDim+kvDim, qDim+2*kvDim)
	return q, k, v, nil
}

type nemotronHState struct {
	mix  []Mamba2LayerState
	kv   LlamaCache
	work nn.QuantProjectionWorkspace
}

func (m *quantNemotronH) newState() *nemotronHState {
	st := &nemotronHState{mix: make([]Mamba2LayerState, len(m.layers)),
		kv: LlamaCache{K: make([]*tensor.Tensor, len(m.layers)), V: make([]*tensor.Tensor, len(m.layers))}}
	for i, l := range m.layers {
		if l.mixer != nil {
			st.mix[i] = newMamba2MixerState(l.mixer)
		}
	}
	return st
}

func (m *quantNemotronH) decode(ctx *backend.Context, st *nemotronHState, token int, logits bool) (*tensor.Tensor, error) {
	scores := 0
	if logits {
		scores = 1
	}
	return m.run(ctx, st, []int{token}, scores)
}

func (m *quantNemotronH) run(ctx *backend.Context, st *nemotronHState, tokens []int, scores int) (*tensor.Tensor, error) {
	x := tensor.New(tensor.F32, tensor.Shape{len(tokens), m.dim})
	if err := m.embedding.GatherRowsF32(x.Storage().F32(), tokens); err != nil {
		return nil, err
	}
	reuse := canReuseQuantBuffers(ctx)
	scratch := newQuantNormScratch(x, reuse)
	for i, l := range m.layers {
		in, err := quantRMSNorm(ctx, l.norm, x, scratch)
		if err != nil {
			return nil, err
		}
		var y *tensor.Tensor
		switch {
		case l.mixer != nil:
			if len(tokens) == 1 {
				y, err = l.mixer.step(ctx, &st.mix[i], in)
			} else {
				y, err = l.mixer.scan(ctx, &st.mix[i], in)
			}
		case l.attention != nil:
			a := l.attention
			q, k, v, projErr := a.project(ctx, in, m.headDim, &st.work)
			if projErr != nil {
				return nil, projErr
			}
			keys, vals := st.kv.bufs.appendKV(st.kv.K, st.kv.V, i, k, v)
			st.kv.K[i], st.kv.V[i] = keys, vals
			// Nemotron-H deliberately has no positional rotation in its attention blocks.
			y, err = exec3(ctx, backend.OpMHA, backend.AttnAttrs{Heads: a.heads, KVHeads: a.kvHeads, Causal: len(tokens) > 1}, q, keys, vals)
			if err == nil {
				y, err = a.qkv.Wo.Forward(ctx, y)
			}
			if err == nil {
				y, err = nemotronHBias(ctx, y, a.outBias)
			}
		case l.moe != nil:
			y, err = l.moe.forward(ctx, in)
		default:
			y, err = l.ffn.forward(ctx, in)
		}
		if err != nil {
			return nil, fmt.Errorf("nlp: Nemotron-H layer %d: %w", i, err)
		}
		if x, err = addQuantResidual(ctx, x, y, reuse); err != nil {
			return nil, err
		}
	}
	if scores == 0 {
		return nil, nil
	}
	// All rows update the recurrent state and KV. Only requested trailing
	// rows need the final normalization and vocabulary projection.
	if scores < len(tokens) {
		last, err := x.Slice(0, len(tokens)-scores, len(tokens))
		if err != nil {
			return nil, err
		}
		x = last
	}
	x, err := quantRMSNorm(ctx, m.norm, x, scratch)
	if err != nil {
		return nil, err
	}
	return m.head.Forward(ctx, x)
}

func (m *quantNemotronH) Generate(prompt []int, maxNew int, sampler TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 || len(prompt) > m.context {
		return nil, fmt.Errorf("nlp: Nemotron-H prompt length outside [1,%d]", m.context)
	}
	for _, tok := range prompt {
		if uint(tok) >= uint(m.embedding.Shape[0]) {
			return nil, fmt.Errorf("nlp: Nemotron-H token %d outside vocabulary", tok)
		}
	}
	out := slices.Clone(prompt)
	maxNew = min(maxNew, m.context-len(prompt))
	if maxNew <= 0 {
		return out, nil
	}
	options := generation.Resolve(opts)
	ctx := NewQuantProjectionContext(m.head)
	if options.Backend != nil {
		ctx = ctx.WithBackend(options.Backend)
	}
	state := m.newState()
	// Bound mixer scratch and routed activations independently of context.
	// CPU keeps the sampling row in the final batch so the layer weights
	// are read once. Other backends retain a single-row sampling step.
	prefix := len(prompt) - 1
	chunk := 1
	switch ctx.Backend.Name() {
	case backend.CPU:
		chunk = m.cpuChunk
		if tail := prefix%chunk + 1; tail >= nemotronMinCPUBatch {
			prefix -= tail - 1
		}
	case backend.CPUQ8K:
		chunk = 128
	}
	for part := range slices.Chunk(prompt[:prefix], chunk) {
		if _, err := m.run(ctx, state, part, 0); err != nil {
			return nil, err
		}
	}
	input := prompt[prefix:]
	for range maxNew {
		logits, err := m.run(ctx, state, input, 1)
		if err != nil {
			return nil, err
		}
		next := sampleToken(sampler, logits, out)
		if uint(next) >= uint(m.embedding.Shape[0]) {
			return nil, fmt.Errorf("nlp: Nemotron-H sampled token %d outside vocabulary", next)
		}
		out = append(out, next)
		input = out[len(out)-1:]
		if options.Stop(next, sampler) {
			break
		}
	}
	return out, nil
}

func (m *quantNemotronH) Close() error {
	var err error
	closeWeights := func(weights ...*nn.QuantLinear) {
		for _, w := range weights {
			if w != nil {
				if e := w.Close(); err == nil {
					err = e
				}
			}
		}
	}
	closeWeights(m.head)
	for _, l := range m.layers {
		switch {
		case l.mixer != nil:
			closeWeights(l.mixer.InProj, l.mixer.OutProj)
		case l.attention != nil:
			a := l.attention
			closeWeights(a.packed, a.qkv.Wq, a.qkv.Wk, a.qkv.Wv, a.qkv.Wo)
		case l.moe != nil:
			r := l.moe
			closeWeights(r.router, r.latentDown, r.latentUp)
			for _, e := range r.experts {
				closeWeights(e.up, e.down)
			}
			if r.shared != nil {
				closeWeights(r.shared.up, r.shared.down)
			}
		case l.ffn != nil:
			closeWeights(l.ffn.up, l.ffn.down)
		}
	}
	return err
}

// NemotronHWeights borrows the validated target stack for device upload.
func (m *quantNemotronH) NemotronHWeights() nemotronh.Weights {
	weights := nemotronh.Weights{
		Context: m.context, Dim: m.dim, HeadDim: m.headDim, Embedding: m.embedding,
		Norm: m.norm, Head: m.head, Layers: make([]nemotronh.Layer, len(m.layers)),
	}
	ffn := func(f *nemotronHFFN) *nemotronh.FFN {
		if f == nil {
			return nil
		}
		return &nemotronh.FFN{Up: f.up, Down: f.down, UpBias: f.upBias, DownBias: f.downBias}
	}
	for i, l := range m.layers {
		dst := &weights.Layers[i]
		dst.Norm = l.norm
		switch {
		case l.mixer != nil:
			m := l.mixer
			dst.Mixer = &nemotronh.Mixer{
				Heads: m.NumHeads, HeadWidth: m.HeadDim, Groups: m.NGroups, Taps: m.DConv, StateWidth: m.N,
				Epsilon: float32(m.Eps), In: m.InProj, Out: m.OutProj, Filter: m.ConvW, Bias: m.ConvB,
				A: m.A, Skip: m.D, DeltaBias: m.DtBias, Gain: m.NormW,
			}
		case l.attention != nil:
			a := l.attention
			dst.Attention = &nemotronh.Attention{
				Heads: a.heads, KVHeads: a.kvHeads, Packed: a.packed, Q: a.qkv.Wq, K: a.qkv.Wk, V: a.qkv.Wv, Out: a.qkv.Wo,
				PackedBias: a.packedBias, OutBias: a.outBias, SeparateBias: [3]*tensor.Tensor{a.qkv.Bq, a.qkv.Bk, a.qkv.Bv},
			}
		case l.moe != nil:
			r := l.moe
			dst.MoE = &nemotronh.MoE{
				Router: r.router, LatentDown: r.latentDown, LatentUp: r.latentUp, Bias: r.bias, Shared: ffn(r.shared),
				TopK: r.topK, Normalize: r.normalize, Scale: float32(r.scale),
			}
		default:
			dst.FFN = ffn(l.ffn)
		}
	}
	return weights
}
