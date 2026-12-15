package gpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

// WithMetalLoRA loads a LoRA adapter next to the base weights. Each call adds
// one adapter; its index is the order of the calls. scale is the default for
// new sequences (1 applies the adapter fully, 0 leaves it off), and
// LoRASequence.SetLoRAScales changes it per sequence.
//
// Every row of a batch may use its own mix of adapters: each adapted
// projection adds Σ scale·(alpha/rank)·B·A·x over the loaded adapters, so a
// single batch serves the base model and several adapters at once. Adapters
// work with dense pre-norm SwiGLU checkpoints (Llama, Mistral, Qwen2, Qwen3)
// and adapt attn_q/k/v/output and ffn_gate/up/down.
func WithMetalLoRA(adapter *nlp.LoRAAdapter, scale float32) MetalBatchOption {
	return func(cfg *metalBatchConfig) {
		cfg.lora = append(cfg.lora, metalLoRAAdapter{adapter: adapter, scale: scale})
	}
}

// LoRASequence is implemented by batch sequences of decoders that load LoRA
// adapters. SetLoRAScales sets one scale per loaded adapter, in load order;
// it must be called before the sequence's first token.
type LoRASequence interface {
	SetLoRAScales(scales []float32) error
	LoRAScales() []float32
}

type metalLoRAAdapter struct {
	adapter *nlp.LoRAAdapter
	scale   float32
}

// metalLoRA holds the stacked adapter factors of every layer.
type metalLoRA struct {
	weightBytes int64
	defaults    []float32
	layers      []loraLayer
	masks       []*loraMask
	scratch     [1]growBuffer // rows × max R
	maxR        int
	host        []float32
	scales      [][]float32 // immutable per-sequence scales in uploaded row order
	active      bool
}

// loraLayer groups the adapted projections by input: q/k/v share one A
// multiplication, as do gate/up. Grouped and separate QKV dispatches
// read the same resident factors.
type loraLayer struct {
	qkv, o, gateUp, down *loraGroup
}

// loraGroup adapts every projection that reads one input: t = x·A, then
// t ⊙= mask, then out_j += t·B_j for each output.
type loraGroup struct {
	a      qweight // [R, in] resident F32, multiplied like a projection weight
	in, r  int
	mask   *loraMask
	fused  buffer // [R, stride] shared by grouped and separate QKV
	stride int
	outs   []loraOutput
}

type loraOutput struct {
	index         int // position in the separate output list
	offset, width int
	b             buffer // [R, width] when the group has no fused layout
}

// loraMask is the per-row scale of every column of a group's R columns.
// Columns are grouped by adapter; widths[a] columns belong to adapter a.
type loraMask struct {
	widths []int
	r      int
	active bool
	sparse bool
	buf    growBuffer
}

type loraTarget struct {
	name  string // GGUF suffix such as "attn_q.weight"
	width int
}

func (b *batchedMetalDecoder) setupLoRA(adapters []metalLoRAAdapter) error {
	if len(adapters) == 0 {
		return nil
	}
	d := b.model
	if reason := loraIneligible(d, b); reason != "" {
		return fmt.Errorf("nlp/gpu: LoRA adapters need a dense pre-norm SwiGLU model: %s", reason)
	}
	l := &metalLoRA{}
	if err := l.buildLayers(adapters, len(d.blocks), d.d, d.qDim, d.kvDim, d.hidden, d); err != nil {
		l.release()
		return err
	}
	b.lora = l
	return nil
}

// With no decoder, plan the same stacks without allocating factor buffers.
// Reserve grouped QKV bands until the device selects its projection kernels.
func (l *metalLoRA) buildLayers(adapters []metalLoRAAdapter, layers, dim, q, kv, hidden int, d *Decoder) error {
	used := map[string]bool{}
	for _, a := range adapters {
		if a.adapter == nil || len(a.adapter.Pairs) == 0 {
			return fmt.Errorf("nlp/gpu: empty LoRA adapter")
		}
		if !(a.scale >= -100 && a.scale <= 100) {
			return fmt.Errorf("nlp/gpu: LoRA scale %g outside [-100, 100]", a.scale)
		}
		l.defaults = append(l.defaults, a.scale)
	}
	for i := range layers {
		prefix := "blk." + strconv.Itoa(i) + "."
		group := func(in int, fused bool, targets ...loraTarget) (*loraGroup, error) {
			return l.buildGroup(d, adapters, prefix, in, fused, targets, used)
		}
		l.layers = append(l.layers, loraLayer{})
		ll := &l.layers[i]
		var err error
		ll.qkv, err = group(dim, d == nil || d.blocks[i].wqkvPrefill != nil,
			loraTarget{"attn_q.weight", q}, loraTarget{"attn_k.weight", kv}, loraTarget{"attn_v.weight", kv})
		if err == nil {
			ll.o, err = group(q, false, loraTarget{"attn_output.weight", dim})
		}
		if err == nil {
			ll.gateUp, err = group(dim, false, loraTarget{"ffn_gate.weight", hidden}, loraTarget{"ffn_up.weight", hidden})
		}
		if err == nil {
			ll.down, err = group(hidden, false, loraTarget{"ffn_down.weight", dim})
		}
		if err != nil {
			return err
		}
	}
	for ai, a := range adapters {
		for _, name := range a.adapter.Names() {
			if !used[strconv.Itoa(ai)+"/"+name] {
				return fmt.Errorf("nlp/gpu: LoRA adapter %d adapts %s, which batched Metal LoRA does not support", ai, name)
			}
		}
	}
	return nil
}

// loraIneligible names the first model feature the LoRA layer path does not
// implement, or returns "".
func loraIneligible(d *Decoder, b *batchedMetalDecoder) string {
	switch {
	case d.qwen35 != nil:
		return "Qwen3.5 hybrid layers"
	case b.mtp != nil:
		return "MTP speculation"
	case d.ffnGELU || d.ffnReLU2 || d.ffnGEGLU || d.ffnGeGLUTanh:
		return "non-SwiGLU feed-forward"
	case d.postNorm || d.sandwich || d.parallelRes || d.parallelTwoNorm || d.normGroups > 1 || d.residualWeights != nil:
		return "non-standard residual or norm layout"
	case d.mla:
		return "multi-head latent attention"
	}
	for _, layer := range d.blocks {
		switch {
		case layer.wqkv != nil || layer.wGU != nil:
			return "fused q/k/v or gate/up projections"
		case layer.wq == nil || layer.wk == nil || layer.wv == nil:
			return "attention without q/k/v projections"
		case layer.moeRouter != nil || layer.dnet != nil || layer.mInX != nil || layer.m2InProj != nil || layer.rwCWr != nil:
			return "mixture-of-experts or recurrent layers"
		case layer.wD == nil || layer.wG == nil || layer.wU == nil:
			return "feed-forward without gate/up/down projections"
		case layer.oBias != nil || layer.fcBias != nil || layer.projBias != nil || layer.gAttn2 != nil || layer.gFFN2 != nil:
			return "output biases or post-norm gains"
		}
	}
	return ""
}

// buildGroup stacks the factors of every adapter for one input group. A has
// one column per (adapter, target, rank) triple; B maps that column back to
// the target's output columns, scaled by the adapter's alpha/rank.
func (l *metalLoRA) buildGroup(d *Decoder, adapters []metalLoRAAdapter, prefix string,
	in int, fused bool, targets []loraTarget, used map[string]bool) (*loraGroup, error) {
	type column struct {
		pair   nlp.LoRAPair
		factor float32
		target int
	}
	widths := make([]int, len(adapters))
	var cols []column
	present := make([]bool, len(targets))
	for ai, a := range adapters {
		for index, t := range targets {
			name := prefix + t.name
			pair, ok := a.adapter.Pairs[name]
			if !ok {
				continue
			}
			used[strconv.Itoa(ai)+"/"+name] = true
			if pair.A == nil || pair.B == nil || pair.A.Ndim() != 2 || pair.B.Ndim() != 2 {
				return nil, fmt.Errorf("nlp/gpu: LoRA %s requires two matrices", name)
			}
			as, bs := pair.A.Shape(), pair.B.Shape()
			if as[0] < 1 || as[0] != bs[1] || as[1] != in || bs[0] != t.width {
				return nil, fmt.Errorf("nlp/gpu: LoRA %s is [%d, %d] for a [%d, %d] weight", name, bs[0], as[1], t.width, in)
			}
			cols = append(cols, column{pair, float32(a.adapter.Factor(pair.Rank())), index})
			present[index] = true
			widths[ai] += pair.Rank()
		}
	}
	r := 0
	for _, w := range widths {
		r += w
	}
	if r == 0 {
		return nil, nil
	}
	g := &loraGroup{in: in, r: r, mask: l.maskFor(widths)}
	outputs := make([]loraOutput, len(targets))
	for i, target := range targets {
		outputs[i] = loraOutput{index: i, width: target.width}
		if fused {
			// Reserve the band even when a target is missing so the
			// grouped result still has the model's [Q | K | V] layout.
			outputs[i].offset = g.stride
			g.stride += target.width
		}
	}
	l.maxR = max(l.maxR, r)
	if d == nil {
		width := int64(in) + int64(g.stride)
		if !fused {
			for i, target := range targets {
				if present[i] {
					width += int64(target.width)
				}
			}
		}
		if width <= 0 || int64(r) > (math.MaxInt64-l.weightBytes)/4/width {
			return nil, fmt.Errorf("nlp/gpu: LoRA weights exceed addressable memory")
		}
		l.weightBytes += 4 * int64(r) * width
		return g, nil
	}
	a := make([]byte, 4*in*r)
	packed := make([]float32, r*g.stride)
	separate := make([][]float32, len(targets))
	if !fused {
		for i, target := range targets {
			if present[i] {
				separate[i] = make([]float32, r*target.width)
			}
		}
	}
	c := 0
	for _, col := range cols {
		rank := col.pair.Rank()
		av, bv := col.pair.A.Storage().F32(), col.pair.B.Storage().F32()
		target := outputs[col.target]
		dst, stride := separate[col.target], target.width
		if fused {
			dst, stride = packed, g.stride
		}
		for k := range rank {
			for i := range in {
				binary.LittleEndian.PutUint32(a[4*((c+k)*in+i):], math.Float32bits(av[k*in+i]))
			}
			for o := range target.width {
				dst[(c+k)*stride+target.offset+o] = col.factor * bv[o*rank+k]
			}
		}
		c += rank
	}
	var err error
	if g.a, err = d.ops.uploadQWeight(a, 0, r, in); err != nil { // GGUF type 0 = F32
		return nil, err
	}
	if fused {
		if g.fused, err = d.ops.newBuffer(packed); err != nil {
			g.release()
			return nil, err
		}
	}
	for i, output := range outputs {
		if !present[i] {
			continue
		}
		if !fused {
			if output.b, err = d.ops.newBuffer(separate[i]); err != nil {
				g.release()
				return nil, err
			}
		}
		g.outs = append(g.outs, output)
	}
	return g, nil
}

func (l *metalLoRA) maskFor(widths []int) *loraMask {
	for _, m := range l.masks {
		if slices.Equal(m.widths, widths) {
			return m
		}
	}
	m := &loraMask{widths: slices.Clone(widths)}
	for _, w := range widths {
		m.r += w
	}
	l.masks = append(l.masks, m)
	return m
}

// uploadLoRA reuses the device masks while the ordered adapter mixes match.
// Sequence scales are cloned on assignment, so the saved slices stay immutable.
func (b *batchedMetalDecoder) uploadLoRA(states []uint32) error {
	l := b.lora
	rows := len(states) / 2
	same := rows == len(l.scales)
	if rows < len(l.scales) {
		clear(l.scales[rows:])
	}
	scales := slices.Grow(l.scales[:0], rows)[:rows]
	// A partially uploaded batch must never count as a cache hit on retry.
	l.scales = nil
	for row := range rows {
		seq := b.slotSequence(states[2*row])
		if seq == nil {
			return fmt.Errorf("nlp/gpu: LoRA row %d has no live sequence", row)
		}
		current := seq.loraScales(l.defaults)
		same = same && slices.Equal(scales[row], current)
		scales[row] = current
	}
	if same {
		l.scales = scales
		return nil
	}
	l.active = false
	for _, mix := range scales {
		if slices.ContainsFunc(mix, func(v float32) bool { return v != 0 }) {
			l.active = true
			break
		}
	}
	if !l.active {
		for _, m := range l.masks {
			m.active = false
		}
		l.scales = scales
		return nil
	}
	d := b.model
	for i := range l.scratch {
		if _, err := l.scratch[i].ensure(d.ops.newBuffer, rows*l.maxR); err != nil {
			return err
		}
	}
	for _, m := range l.masks {
		need := rows * m.r
		if cap(l.host) < need {
			l.host = make([]float32, need)
		}
		host := l.host[:need]
		zeros := 0
		for row, s := range scales {
			c := row * m.r
			for a, w := range m.widths {
				if s[a] == 0 {
					zeros += w
				}
				for range w {
					host[c] = s[a]
					c++
				}
			}
		}
		// An adapter can target only some layers or projections. Skip the
		// upload and both matrix products when no row uses this group.
		m.active = zeros < need
		if !m.active {
			continue
		}
		m.sparse = zeros >= need/3
		buf, err := m.buf.ensure(d.ops.newBuffer, need)
		if err != nil {
			return err
		}
		if err := buf.UploadF32(host); err != nil {
			return err
		}
	}
	l.scales = scales
	return nil
}

// slotSequence maps a row's cache base back to its sequence.
func (b *batchedMetalDecoder) slotSequence(base uint32) *metalBatchSequence {
	slot := int(base)
	if b.paged == nil {
		slot = int(base) / (b.model.maxLen * b.model.kvDim)
	}
	if slot < 0 || slot >= len(b.slots) {
		return nil
	}
	return b.slots[slot]
}

func (g *loraGroup) active() bool {
	return g != nil && g.mask.active
}

// recordLoRA records out += ((x·A) ⊙ mask)·B for each of the group's
// outputs. Pass either one grouped destination or the separate buffers in
// target order after recording the base projections.
func (b *batchedMetalDecoder) recordLoRA(r recorder, g *loraGroup, x buffer, rows int, outs ...buffer) error {
	if !g.active() {
		return nil
	}
	d, t := b.model, b.lora.scratch[0].b
	var projected bool
	var err error
	if projection, ok := r.(interface {
		MaskedF32Projection(input buffer, weight qweight, mask, out buffer, rows int) (bool, error)
	}); ok && g.mask.sparse && rows >= 8 && rows <= 32 && g.in >= 1024 && g.r <= 192 {
		projected, err = projection.MaskedF32Projection(x, g.a, g.mask.buf.b, t, rows)
		if err != nil {
			return err
		}
	}
	if projected {
		err = recordBarrier(r)
	} else {
		err = firstErr(quantLinear{w: g.a}.record(r, x, t, rows), recordBarrier(r),
			d.binElem(r, t, g.mask.buf.b, t, binaryMul, rows, g.r), recordBarrier(r))
	}
	if err != nil {
		return err
	}
	if g.fused == nil {
		for _, o := range g.outs {
			if err := r.MatMulAcc(t, o.b, outs[o.index], rows, g.r, o.width); err != nil {
				return err
			}
		}
		return nil
	}
	if len(outs) == 1 {
		return r.MatMulAcc(t, g.fused, outs[0], rows, g.r, g.stride)
	}
	bands, ok := r.(interface {
		MatMulAccStridedB(a, b, c buffer, rows, k, n, stride, offset int) error
	})
	if !ok {
		return fmt.Errorf("nlp/gpu: Metal recorder lacks strided LoRA accumulation")
	}
	for _, o := range g.outs {
		if err := bands.MatMulAccStridedB(t, g.fused, outs[o.index], rows, g.r, o.width, g.stride, o.offset); err != nil {
			return err
		}
	}
	return nil
}

// Apply the adapter before the per-head normalization.
func (b *batchedMetalDecoder) recordLoRAQKV(r recorder, group *loraGroup, layer block, rows int) error {
	d := b.model
	e := firstErr(layer.wq.record(r, d.xn.b, d.q.b, rows), layer.wk.record(r, d.xn.b, d.k.b, rows),
		layer.wv.record(r, d.xn.b, d.v_.b, rows))
	e = firstErr(e, b.recordLoRA(r, group, d.xn.b, rows, d.q.b, d.k.b, d.v_.b))
	for _, bias := range []struct {
		b, out buffer
		width  int
	}{{layer.qBias, d.q.b, d.qDim}, {layer.kBias, d.k.b, d.kvDim}, {layer.vBias, d.v_.b, d.kvDim}} {
		if bias.b != nil {
			e = firstErr(e, r.AddBias(bias.out, bias.b, bias.out, rows, bias.width))
		}
	}
	if e == nil && !layer.qkNormAfterRoPE {
		e = firstErr(recordBarrier(r), d.recordSeparateQKNorm(r, layer, rows))
	}
	return e
}

// recordLoRAFFN applies the attention output and feed-forward deltas
// before their respective residual additions.
func (b *batchedMetalDecoder) recordLoRAFFN(r recorder, ll loraLayer, layer block, rows int) error {
	d := b.model
	// ao = attn·(Wo + ΔWo), then dx += ao and xn2 = norm(dx), fused when the
	// recorder can.
	err := firstErr(layer.wo.record(r, d.attn.b, d.ao.b, rows),
		b.recordLoRA(r, ll.o, d.attn.b, rows, d.ao.b), recordBarrier(r))
	used := false
	if fused, ok := r.(interface {
		ResidualRMSNorm(residual, update, gain, out buffer, rows, dim int, eps float32) (bool, error)
	}); ok && err == nil && layer.bFFN == nil && !d.lnBias {
		used, err = fused.ResidualRMSNorm(d.dx.b, d.ao.b, layer.gFFN, d.xn2.b, rows, d.d, d.eps)
	}
	if !used {
		err = firstErr(err, d.binElem(r, d.dx.b, d.ao.b, d.dx.b, binaryAdd, rows, d.d), recordBarrier(r),
			d.norm(r, d.dx.b, layer.gFFN, layer.bFFN, d.xn2.b, rows))
	}
	if err = firstErr(err, recordBarrier(r)); err != nil {
		return err
	}
	// gate/up with their deltas, then SwiGLU into gate.
	err = firstErr(layer.wG.record(r, d.xn2.b, d.gate.b, rows), layer.wU.record(r, d.xn2.b, d.up.b, rows),
		b.recordLoRA(r, ll.gateUp, d.xn2.b, rows, d.gate.b, d.up.b), recordBarrier(r), d.binElem(r, d.gate.b, d.up.b, d.gate.b, binarySwiGLU, rows, d.hidden))
	// dx += swiglu·Wdown, then dx += swiglu·ΔWdown. Both add into dx, so a
	// barrier separates them.
	if err = firstErr(err, recordBarrier(r)); err != nil {
		return err
	}
	if q, ok := layer.wD.(quantLinear); ok {
		if err := q.accumulate(r, d.gate.b, d.dx.b, rows); err != gpudecode.ErrQuantAccUnsupported {
			return firstErr(err, recordBarrier(r), b.recordLoRA(r, ll.down, d.gate.b, rows, d.dx.b), recordBarrier(r))
		}
	}
	return firstErr(layer.wD.record(r, d.gate.b, d.mo.b, rows),
		b.recordLoRA(r, ll.down, d.gate.b, rows, d.mo.b), recordBarrier(r),
		d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d), recordBarrier(r))
}

func (l *metalLoRA) release() {
	if l == nil {
		return
	}
	for _, ll := range l.layers {
		for _, g := range []*loraGroup{ll.qkv, ll.o, ll.gateUp, ll.down} {
			g.release()
		}
	}
	for _, m := range l.masks {
		m.buf.release()
	}
	for i := range l.scratch {
		l.scratch[i].release()
	}
}

func (g *loraGroup) release() {
	if g == nil {
		return
	}
	if g.a != nil {
		g.a.Close()
	}
	if g.fused != nil {
		g.fused.Release()
	} else {
		for _, o := range g.outs {
			o.b.Release()
		}
	}
}

func (l *metalLoRA) checkScales(scales []float32) error {
	if l == nil {
		return fmt.Errorf("nlp/gpu: decoder has no LoRA adapters")
	}
	if scales != nil && len(scales) != len(l.defaults) {
		return fmt.Errorf("nlp/gpu: %d LoRA scales for %d adapters", len(scales), len(l.defaults))
	}
	for _, v := range scales {
		if !(v >= -100 && v <= 100) {
			return fmt.Errorf("nlp/gpu: LoRA scale %g outside [-100, 100]", v)
		}
	}
	return nil
}

// SetLoRAScales sets this sequence's adapter scales; see LoRASequence.
func (s *metalBatchSequence) SetLoRAScales(scales []float32) error {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	l := b.lora
	if err := l.checkScales(scales); err != nil {
		return err
	}
	if s.length != 0 && b.loraKeyFor(scales) != s.loraKey() {
		return fmt.Errorf("nlp/gpu: LoRA scales must be set before the first token")
	}
	s.lora = slices.Clone(scales)
	if b.prefixes != nil && b.slots[s.slot] == s {
		b.prefixes[s.slot].lora = s.loraKey()
	}
	return nil
}

// LoRAScales returns the sequence's adapter scales.
func (s *metalBatchSequence) LoRAScales() []float32 {
	b := s.decoder
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.lora == nil {
		return nil
	}
	return slices.Clone(s.loraScales(b.lora.defaults))
}

func (s *metalBatchSequence) loraScales(defaults []float32) []float32 {
	if s.lora != nil {
		return s.lora
	}
	return defaults
}

// loraKey identifies a sequence's adapter mix for prefix reuse: KV computed
// under one mix is wrong for another.
func (s *metalBatchSequence) loraKey() string {
	if s.decoder == nil {
		return ""
	}
	return s.decoder.loraKeyFor(s.lora)
}

// loraKeyFor returns the prefix key of scales; nil means the defaults. Mixes
// with every scale 0 share the base model's empty key.
func (b *batchedMetalDecoder) loraKeyFor(scales []float32) string {
	l := b.lora
	if l == nil {
		return ""
	}
	if scales == nil {
		scales = l.defaults
	}
	if !slices.ContainsFunc(scales, func(v float32) bool { return v != 0 }) {
		return ""
	}
	// Keys are local to the decoder. Fixed-width bits keep adapter order
	// and exact scales without formatting each float into a separate string.
	var sb strings.Builder
	sb.Grow(4 * len(scales))
	var bits [4]byte
	for _, v := range scales {
		binary.LittleEndian.PutUint32(bits[:], math.Float32bits(v))
		sb.Write(bits[:])
	}
	return sb.String()
}

// loraBatchDecoder is a batched decoder with LoRA adapters.
type loraBatchDecoder interface {
	LoRAAdapters() int
	NewLoRASequenceForPrompt(prompt []int, scales []float32) gpudecode.BatchSequence
}

// LoRAAdapters returns the number of loaded adapters.
func (b *batchedMetalDecoder) LoRAAdapters() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.lora == nil {
		return 0
	}
	return len(b.lora.defaults)
}

// checkBatchLoRA validates a request's adapter scales against dec.
func checkBatchLoRA(dec gpudecode.BatchedLlama, scales []float32) error {
	if scales == nil {
		return nil
	}
	l, ok := dec.(loraBatchDecoder)
	if !ok {
		return fmt.Errorf("nlp/gpu: the decoder has no LoRA adapters")
	}
	count := l.LoRAAdapters()
	if count == 0 {
		return fmt.Errorf("nlp/gpu: the decoder has no LoRA adapters")
	}
	if len(scales) != count {
		return fmt.Errorf("nlp/gpu: %d LoRA scales for %d adapters", len(scales), count)
	}
	for _, v := range scales {
		if !(v >= -100 && v <= 100) {
			return fmt.Errorf("nlp/gpu: LoRA scale %g outside [-100, 100]", v)
		}
	}
	return nil
}

// reserveLoRA reserves a sequence with the request's adapter scales, reusing
// only prompt KV computed with the same scales.
func reserveLoRA(dec gpudecode.BatchedLlama, r *scheduledBatchRequest) gpudecode.BatchSequence {
	var seq gpudecode.BatchSequence
	if r.reusePrompt {
		seq = dec.(loraBatchDecoder).NewLoRASequenceForPrompt(r.history, r.lora)
	} else if seq = dec.NewSequence(); seq != nil {
		if seq.(LoRASequence).SetLoRAScales(r.lora) != nil {
			seq.Release()
			return nil
		}
	}
	if seq != nil {
		r.pos = seq.Len()
		if !r.preempted {
			r.stream.cached.Store(int64(r.pos))
		}
	}
	return seq
}
