package nlp

import (
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type gemmaTextWeights struct {
	raw     *gguf.RawFileHandle
	arch    string
	tensors map[string]gguf.QuantTensor
}

func loadQuantGemmaText(raw *gguf.RawFileHandle) (*quantGemmaText, error) {
	meta := raw.Metadata
	arch, _ := meta["general.architecture"].(string)
	// EmbeddingGemma has Gemma 3's layers; only its attention differs.
	isGemma3 := arch == "gemma3" || arch == "gemma-embedding"
	key := func(name string) string { return arch + "." + name }
	m := &quantGemmaText{normalizeValue: !isGemma3}
	var layers, heads, hidden, window, experts, expertHidden int
	var global, local gemmaTextAttention
	for _, field := range []struct {
		key string
		dst *int
	}{
		{"block_count", &layers}, {"embedding_length", &m.dim},
		{"context_length", &m.context}, {"feed_forward_length", &hidden},
		{"attention.head_count", &heads},
		{"attention.key_length", &global.width},
	} {
		n, err := metaPositiveInt(meta, key(field.key))
		if err != nil {
			return nil, err
		}
		*field.dst = n
	}
	if _, exists := meta[key("attention.sliding_window")]; exists || !isGemma3 {
		var err error
		window, err = metaInt(meta, key("attention.sliding_window"))
		if err != nil || window < 0 || !isGemma3 && window == 0 {
			return nil, fmt.Errorf("nlp: invalid %s sliding window", arch)
		}
	}
	if isGemma3 {
		local.width, local.rotary, global.rotary = global.width, global.width, global.width
	} else {
		for _, field := range []struct {
			name string
			dst  *int
		}{
			{"attention.key_length_swa", &local.width}, {"rope.dimension_count", &global.rotary},
			{"rope.dimension_count_swa", &local.rotary},
		} {
			n, err := metaPositiveInt(meta, key(field.name))
			if err != nil {
				return nil, err
			}
			*field.dst = n
		}
	}
	for _, field := range []string{"attention.shared_kv_layers", "embedding_length_per_layer_input"} {
		if _, ok := meta[key(field)]; ok {
			n, err := metaInt(meta, key(field))
			if err != nil {
				return nil, err
			}
			if n != 0 {
				return nil, fmt.Errorf("nlp: unsupported %s %s = %d", arch, field, n)
			}
		}
	}
	m.epsilon = float32(metaFloat(meta, key("attention.layer_norm_rms_epsilon"), 1e-6))
	m.logitCap = metaFloat(meta, key("final_logit_softcapping"), 0)
	if !(m.epsilon > 0) || math.IsInf(float64(m.epsilon), 0) || !(m.logitCap >= 0) || math.IsInf(m.logitCap, 0) {
		return nil, fmt.Errorf("nlp: invalid %s normalization epsilon or logit cap", arch)
	}
	for _, mode := range []struct {
		suffix string
		cfg    *gemmaTextAttention
		base   float64
	}{{"", &global, 1e6}, {"_swa", &local, 1e4}} {
		cfg := mode.cfg
		cfg.heads = heads
		valueSuffix := mode.suffix
		if isGemma3 {
			valueSuffix = ""
			cfg.scoreScale = 1
		} else {
			cfg.scoreScale = math.Sqrt(float64(cfg.width))
		}
		if isGemma3 && layers == 62 {
			cfg.scoreScale = math.Sqrt(float64(cfg.width) / float64(m.dim/heads))
		}
		values, err := metaPositiveInt(meta, key("attention.value_length"+valueSuffix))
		if err != nil {
			return nil, err
		}
		cfg.base = metaFloat(meta, key("rope.freq_base"+mode.suffix), mode.base)
		if values != cfg.width || math.IsInf(cfg.scoreScale, 0) || cfg.width > math.MaxInt/heads || cfg.rotary > cfg.width ||
			cfg.rotary%2 != 0 || !(cfg.base > 0) || math.IsInf(cfg.base, 0) {
			return nil, fmt.Errorf("nlp: invalid %s attention geometry for suffix %q", arch, mode.suffix)
		}
	}
	local.window = min(window, m.context)
	pattern, ok := meta[key("attention.sliding_window_pattern")].([]any)
	if isGemma3 && window == 0 {
		pattern = make([]any, layers)
		for i := range pattern {
			pattern[i] = false
		}
	} else if !ok && isGemma3 {
		period := 6
		if _, exists := meta[key("attention.sliding_window_pattern")]; exists {
			var err error
			period, err = metaInt(meta, key("attention.sliding_window_pattern"))
			if err != nil || period < 0 {
				return nil, fmt.Errorf("nlp: invalid Gemma 3 sliding window period")
			}
		}
		pattern = make([]any, layers)
		for i := range pattern {
			pattern[i] = period == 0 || i%period < period-1
		}
	}
	if len(pattern) != layers {
		return nil, fmt.Errorf("nlp: %s sliding window pattern must have %d booleans", arch, layers)
	}
	kvHeads, err := metaIntVec(meta, key("attention.head_count_kv"), layers)
	if err != nil {
		return nil, err
	}
	if _, ok := meta[key("expert_count")]; ok {
		experts, err = metaPositiveInt(meta, key("expert_count"))
		if err != nil {
			return nil, err
		}
		m.topK, err = metaPositiveInt(meta, key("expert_used_count"))
		if err != nil {
			return nil, err
		}
		expertHidden, err = metaPositiveInt(meta, key("expert_feed_forward_length"))
		if err != nil {
			return nil, err
		}
		if m.topK > experts || expertHidden > math.MaxInt/2 {
			return nil, fmt.Errorf("nlp: invalid Gemma 4 expert dimensions")
		}
	}
	weights := gemmaTextWeights{raw: raw, tensors: raw.Tensors, arch: arch}
	m.embedding = weights.tensors["token_embd.weight"]
	if len(m.embedding.Shape) != 2 || m.embedding.Shape[0] <= 0 || m.embedding.Shape[1] != m.dim {
		return nil, fmt.Errorf("nlp: invalid %s token embedding shape %v", arch, m.embedding.Shape)
	}
	if err := m.embedding.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: %s token embedding: %w", arch, err)
	}
	headName := "output.weight"
	if _, ok := weights.tensors[headName]; !ok {
		headName = "token_embd.weight"
	}
	m.output, err = weights.projection(headName, m.embedding.Shape[0], m.dim)
	if err != nil {
		return nil, err
	}
	m.norm, err = weights.vector("output_norm.weight", m.dim)
	if err != nil {
		return nil, err
	}
	if _, ok := weights.tensors["rope_freqs.weight"]; ok {
		global.factors, err = weights.vector("rope_freqs.weight", global.rotary/2)
		if err != nil {
			return nil, err
		}
		for _, f := range global.factors {
			if !(f > 0) || math.IsInf(float64(f), 0) {
				return nil, fmt.Errorf("nlp: invalid %s RoPE frequency divisor %g", arch, f)
			}
		}
	}
	global.setFrequencies()
	local.setFrequencies()
	m.layers = make([]gemmaTextLayer, layers)
	for i, sliding := range pattern {
		useLocal, ok := sliding.(bool)
		if !ok || kvHeads[i] <= 0 || heads%kvHeads[i] != 0 {
			return nil, fmt.Errorf("nlp: invalid %s attention metadata for layer %d", arch, i)
		}
		cfg := global
		if useLocal {
			cfg = local
		}
		cfg.kvHeads = kvHeads[i]
		if err := weights.loadLayer(&m.layers[i], fmt.Sprintf("blk.%d.", i), cfg, m.dim, hidden, experts, expertHidden); err != nil {
			return nil, err
		}
	}
	return m, nil
}

func (w gemmaTextWeights) projection(name string, out, in int) (*nn.QuantLinear, error) {
	q := w.tensors[name]
	if !slices.Equal(q.Shape, tensor.Shape{out, in}) || !quantMatMulSupported(q.GGType) {
		return nil, fmt.Errorf("nlp: %s %s has shape %v and type %d, want supported quantized [%d %d]", w.arch, name, q.Shape, q.GGType, out, in)
	}
	pages, offset, _ := w.raw.MappedTensorPages(name)
	linear, err := gemmaTextLinear(q, pages, offset)
	if err != nil {
		return nil, fmt.Errorf("nlp: %s %s: %w", w.arch, name, err)
	}
	return linear, nil
}

func gemmaTextLinear(q gguf.QuantTensor, pages []byte, offset int) (*nn.QuantLinear, error) {
	if len(pages) > 0 {
		return nn.NewMappedQuantLinear(q, pages, offset)
	}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		return nil, err
	}
	return &nn.QuantLinear{Weight: q.Data, QT: gguf.QuantType(q.GGType), In: q.Shape[1], Out: q.Shape[0]}, nil
}

func (w gemmaTextWeights) vector(name string, n int) ([]float32, error) {
	q := w.tensors[name]
	if !slices.Equal(q.Shape, tensor.Shape{n}) {
		return nil, fmt.Errorf("nlp: %s %s has shape %v, want [%d]", w.arch, name, q.Shape, n)
	}
	q.Shape = tensor.Shape{1, n}
	if err := q.GatherRowsF32(nil, nil); err != nil {
		return nil, fmt.Errorf("nlp: %s %s: %w", w.arch, name, err)
	}
	dst := make([]float32, n)
	if err := q.GatherRowsF32(dst, []int{0}); err != nil {
		return nil, fmt.Errorf("nlp: %s %s: %w", w.arch, name, err)
	}
	return dst, nil
}

func (w gemmaTextWeights) loadLayer(l *gemmaTextLayer, p string, cfg gemmaTextAttention, dim, hidden, experts, expertHidden int) error {
	l.attention = cfg
	qWidth, kvWidth := cfg.heads*cfg.width, cfg.kvHeads*cfg.width
	for _, field := range []struct {
		name    string
		out, in int
		dst     **nn.QuantLinear
	}{
		{"attn_q.weight", qWidth, dim, &l.q}, {"attn_k.weight", kvWidth, dim, &l.k},
		{"attn_output.weight", dim, qWidth, &l.o}, {"ffn_gate.weight", hidden, dim, &l.ffn.Gate},
		{"ffn_up.weight", hidden, dim, &l.ffn.Up}, {"ffn_down.weight", dim, hidden, &l.ffn.Down},
	} {
		q, err := w.projection(p+field.name, field.out, field.in)
		if err != nil {
			return err
		}
		*field.dst = q
	}
	if _, ok := w.tensors[p+"attn_v.weight"]; ok || cfg.window != 0 || w.arch == "gemma3" || w.arch == "gemma-embedding" {
		v, err := w.projection(p+"attn_v.weight", kvWidth, dim)
		if err != nil {
			return err
		}
		l.v = v
	}
	for _, field := range []struct {
		name string
		n    int
		dst  *[]float32
	}{
		{"attn_norm.weight", dim, &l.attnNorm}, {"attn_q_norm.weight", cfg.width, &l.qNorm},
		{"attn_k_norm.weight", cfg.width, &l.kNorm}, {"post_attention_norm.weight", dim, &l.postAttnNorm},
		{"ffn_norm.weight", dim, &l.ffnNorm}, {"post_ffw_norm.weight", dim, &l.postFFNNorm},
	} {
		v, err := w.vector(p+field.name, field.n)
		if err != nil {
			return err
		}
		*field.dst = v
	}
	l.scale = 1
	if _, ok := w.tensors[p+"layer_output_scale.weight"]; ok {
		v, err := w.vector(p+"layer_output_scale.weight", 1)
		if err != nil {
			return err
		}
		l.scale = v[0]
	}
	if router, ok := w.tensors[p+"ffn_gate_inp.weight"]; ok {
		return w.loadExperts(l, p, router, dim, experts, expertHidden)
	}
	return nil
}

func (w gemmaTextWeights) loadExperts(l *gemmaTextLayer, p string, router gguf.QuantTensor, dim, count, hidden int) error {
	if count == 0 || !slices.Equal(router.Shape, tensor.Shape{count, dim}) {
		return fmt.Errorf("nlp: invalid Gemma 4 router shape %v for %s", router.Shape, p)
	}
	r := &gemma4Experts{}
	var err error
	r.router, err = decodeRouterWeights(router)
	if err != nil {
		return fmt.Errorf("nlp: Gemma 4 %s router: %w", p, err)
	}
	for _, field := range []struct {
		name string
		n    int
		dst  *[]float32
	}{
		{"ffn_gate_inp.scale", dim, &r.routerScale}, {"ffn_down_exps.scale", count, &r.expertScale},
		{"pre_ffw_norm_2.weight", dim, &r.preNorm}, {"post_ffw_norm_1.weight", dim, &r.sharedNorm},
		{"post_ffw_norm_2.weight", dim, &r.postNorm},
	} {
		v, err := w.vector(p+field.name, field.n)
		if err != nil {
			return err
		}
		*field.dst = v
	}

	gateUp, err := w.expertBank(p+"ffn_gate_up_exps.weight", count, 2*hidden, dim)
	if err != nil {
		return err
	}
	down, err := w.expertBank(p+"ffn_down_exps.weight", count, dim, hidden)
	if err != nil {
		return err
	}
	r.experts = make([]QuantGeGLU, count)
	for i := range r.experts {
		expert := &r.experts[i]
		expert.Gate, err = gateUp.projection(i, 0, hidden)
		if err != nil {
			return fmt.Errorf("nlp: Gemma 4 %s expert %d gate: %w", p, i, err)
		}
		expert.Up, err = gateUp.projection(i, hidden, hidden)
		if err != nil {
			return fmt.Errorf("nlp: Gemma 4 %s expert %d up: %w", p, i, err)
		}
		expert.Down, err = down.projection(i, 0, dim)
		if err != nil {
			return fmt.Errorf("nlp: Gemma 4 %s expert %d down: %w", p, i, err)
		}
	}
	l.routed = r
	return nil
}

type gemma4ExpertBank struct {
	quantizedMatrices
	pages  []byte
	offset int
}

func (b gemma4ExpertBank) projection(expert, firstRow, rows int) (*nn.QuantLinear, error) {
	stride := b.matrixBytes / b.out
	start := expert*b.matrixBytes + firstRow*stride
	end := start + rows*stride
	q := gguf.QuantTensor{
		Data: b.data[start:end:end], GGType: uint32(b.qt),
		Shape: tensor.Shape{rows, b.in},
	}
	return gemmaTextLinear(q, b.pages, b.offset+start)
}

func (w gemmaTextWeights) expertBank(name string, count, out, in int) (gemma4ExpertBank, error) {
	q := w.tensors[name]
	if !slices.Equal(q.Shape, tensor.Shape{count, out, in}) || !quantMatMulSupported(q.GGType) {
		return gemma4ExpertBank{}, fmt.Errorf("nlp: %s %s has shape %v and type %d, want supported quantized [%d %d %d]", w.arch, name, q.Shape, q.GGType, count, out, in)
	}
	bank, err := splitQuantizedMatrices(q)
	if err != nil {
		return gemma4ExpertBank{}, fmt.Errorf("nlp: %s %s: %w", w.arch, name, err)
	}
	pages, offset, _ := w.raw.MappedTensorPages(name)
	return gemma4ExpertBank{quantizedMatrices: bank, pages: pages, offset: offset}, nil
}
