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
	defaults []float32
	layers   []loraLayer
	masks    []*loraMask
	scratch  [1]growBuffer // rows × max R
	maxR     int
	host     []float32
	active   bool
}

// loraLayer groups the adapted projections by input: q/k/v share one A
// multiplication, as do gate/up. qkvFused writes q/k/v into the grouped
// projection's [q | k | v] rows when the layer has one.
type loraLayer struct {
	qkv, qkvFused, o, gateUp, down *loraGroup
}

// loraGroup adapts every projection that reads one input: t = x·A, then
// t ⊙= mask, then out_j += t·B_j for each output.
type loraGroup struct {
	a    qweight // [R, in] resident F32, multiplied like a projection weight
	in   int
	r    int
	mask *loraMask
	outs []loraOutput
}

type loraOutput struct {
	target string // q, k, v, o, gate, up, down
	b      buffer // [R, width]
	width  int
}

// loraMask is the per-row scale of every column of a group's R columns.
// Columns are grouped by adapter; widths[a] columns belong to adapter a.
type loraMask struct {
	widths []int
	r      int
	sparse bool
	buf    growBuffer
}

// loraTarget is one adapted base tensor and the group output it feeds.
// offset is the first output column it writes; separate projections use 0.
type loraTarget struct {
	name   string // GGUF suffix such as "attn_q.weight"
	output string
	offset int // first output column
	width  int // the projection's output width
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
	newBuffer := d.ops.newBuffer
	for i := range d.blocks {
		prefix := "blk." + strconv.Itoa(i) + "."
		group := func(in int, outputs map[string]int, targets ...loraTarget) (*loraGroup, error) {
			g, err := l.buildGroup(newBuffer, d.ops.uploadQWeight, adapters, prefix, in, outputs, targets, used)
			return g, err
		}
		var ll loraLayer
		var err error
		ll.qkv, err = group(d.d, map[string]int{"q": d.qDim, "k": d.kvDim, "v": d.kvDim},
			loraTarget{"attn_q.weight", "q", 0, d.qDim}, loraTarget{"attn_k.weight", "k", 0, d.kvDim}, loraTarget{"attn_v.weight", "v", 0, d.kvDim})
		if err == nil && d.blocks[i].wqkvPrefill != nil {
			ll.qkvFused, err = group(d.d, map[string]int{"qkv": d.qDim + 2*d.kvDim},
				loraTarget{"attn_q.weight", "qkv", 0, d.qDim}, loraTarget{"attn_k.weight", "qkv", d.qDim, d.kvDim},
				loraTarget{"attn_v.weight", "qkv", d.qDim + d.kvDim, d.kvDim})
		}
		if err == nil {
			ll.o, err = group(d.qDim, map[string]int{"o": d.d}, loraTarget{"attn_output.weight", "o", 0, d.d})
		}
		if err == nil {
			ll.gateUp, err = group(d.d, map[string]int{"gate": d.hidden, "up": d.hidden},
				loraTarget{"ffn_gate.weight", "gate", 0, d.hidden}, loraTarget{"ffn_up.weight", "up", 0, d.hidden})
		}
		if err == nil {
			ll.down, err = group(d.hidden, map[string]int{"down": d.d}, loraTarget{"ffn_down.weight", "down", 0, d.d})
		}
		if err != nil {
			l.release()
			return err
		}
		l.layers = append(l.layers, ll)
	}
	for ai, a := range adapters {
		for _, name := range a.adapter.Names() {
			if !used[strconv.Itoa(ai)+"/"+name] {
				l.release()
				return fmt.Errorf("nlp/gpu: LoRA adapter %d adapts %s, which batched Metal LoRA does not support", ai, name)
			}
		}
	}
	b.lora = l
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
func (l *metalLoRA) buildGroup(newBuffer func([]float32) (buffer, error), uploadWeight func([]byte, uint32, int, int) (qweight, error), adapters []metalLoRAAdapter, prefix string,
	in int, outputs map[string]int, targets []loraTarget, used map[string]bool) (*loraGroup, error) {
	type column struct {
		pair   nlp.LoRAPair
		factor float32
		target loraTarget
	}
	widths := make([]int, len(adapters))
	var cols []column
	for ai, a := range adapters {
		for _, t := range targets {
			name := prefix + t.name
			pair, ok := a.adapter.Pairs[name]
			if !ok {
				continue
			}
			used[strconv.Itoa(ai)+"/"+name] = true
			as, bs := pair.A.Shape(), pair.B.Shape()
			if as[1] != in || bs[0] != t.width {
				return nil, fmt.Errorf("nlp/gpu: LoRA %s is [%d, %d] for a [%d, %d] weight", name, bs[0], as[1], t.width, in)
			}
			cols = append(cols, column{pair, float32(a.adapter.Factor(pair.Rank())), t})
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
	a := make([]byte, 4*in*r)
	bs := map[string][]float32{}
	for name, width := range outputs {
		bs[name] = make([]float32, r*width)
	}
	c := 0
	for _, col := range cols {
		rank := col.pair.Rank()
		av, bv := col.pair.A.Storage().F32(), col.pair.B.Storage().F32()
		out := col.pair.B.Shape()[0]
		width := outputs[col.target.output]
		dst := bs[col.target.output]
		for k := range rank {
			for i := range in {
				binary.LittleEndian.PutUint32(a[4*((c+k)*in+i):], math.Float32bits(av[k*in+i]))
			}
			for o := range out {
				dst[(c+k)*width+col.target.offset+o] = col.factor * bv[o*rank+k]
			}
		}
		c += rank
	}
	g := &loraGroup{in: in, r: r, mask: l.maskFor(widths)}
	var err error
	if g.a, err = uploadWeight(a, 0, r, in); err != nil { // GGUF type 0 = F32
		return nil, err
	}
	names := make([]string, 0, len(outputs))
	for name := range outputs {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		used := false
		for _, col := range cols {
			used = used || col.target.output == name
		}
		if !used {
			continue
		}
		buf, err := newBuffer(bs[name])
		if err != nil {
			g.release()
			return nil, err
		}
		g.outs = append(g.outs, loraOutput{target: name, b: buf, width: outputs[name]})
	}
	l.maxR = max(l.maxR, r)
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

// upload writes each row's adapter scales into every mask. It reports
// whether any row uses an adapter; when none does, the layers skip LoRA.
func (b *batchedMetalDecoder) uploadLoRA(states []uint32) error {
	l := b.lora
	rows := len(states) / 2
	scales := make([][]float32, rows)
	l.active = false
	for row := range rows {
		seq := b.slotSequence(states[2*row])
		if seq == nil {
			return fmt.Errorf("nlp/gpu: LoRA row %d has no live sequence", row)
		}
		scales[row] = seq.loraScales(l.defaults)
		for _, s := range scales[row] {
			l.active = l.active || s != 0
		}
	}
	if !l.active {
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
		m.sparse = zeros >= need/3
		buf, err := m.buf.ensure(d.ops.newBuffer, need)
		if err != nil {
			return err
		}
		if err := buf.UploadF32(host); err != nil {
			return err
		}
	}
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

// recordLoRA records out += ((x·A) ⊙ mask)·B for each of the group's
// outputs. outs maps an output name to the buffer that receives it; the
// projection that wrote that buffer must be recorded before this call.
func (b *batchedMetalDecoder) recordLoRA(r recorder, g *loraGroup, x buffer, rows int, outs map[string]buffer) error {
	if g == nil {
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
	for _, o := range g.outs {
		err = firstErr(err, r.MatMulAcc(t, o.b, outs[o.target], rows, g.r, o.width))
	}
	return err
}

// recordLoRALayer is recordLayer for decoders with adapters. It keeps the
// projections separate from their epilogues so each adapter delta lands
// before the norm, activation or residual add that follows it.
func (b *batchedMetalDecoder) recordLoRALayer(r recorder, attention metalBatchAttention, index int, layer block, rows int, states []uint32, tiledPrefill bool) error {
	d, ll := b.model, b.lora.layers[index]
	if err := firstErr(d.recordAttnNorm(r, layer, rows), recordBarrier(r)); err != nil {
		return err
	}
	q, k, v := d.q.b, d.k.b, d.v_.b
	qStride, kvStride, kOff, vOff := d.qDim, d.kvDim, 0, 0
	if layer.wqkvPrefill != nil && rows >= layer.minMixedQKVRows &&
		(layer.maxMixedQKVRows == 0 || rows <= layer.maxMixedQKVRows) {
		// The grouped projection writes [q | k | v] rows, as in recordLayer.
		q, k, v = d.qkv.b, d.qkv.b, d.qkv.b
		qStride = d.qDim + 2*d.kvDim
		kvStride, kOff, vOff = qStride, d.qDim, d.qDim+d.kvDim
		if err := firstErr(d.recordQKVProjWith(r, layer.wqkvPrefill, layer.qkvBias, rows),
			b.recordLoRA(r, ll.qkvFused, d.xn.b, rows, map[string]buffer{"qkv": d.qkv.b}),
			recordBarrier(r), d.recordQKNorm(r, layer, rows, qStride)); err != nil {
			return err
		}
		return b.recordLoRAAttentionFFN(r, attention, index, layer, rows, states, tiledPrefill, q, k, v, qStride, kvStride, kOff, vOff)
	}
	e := firstErr(layer.wq.record(r, d.xn.b, d.q.b, rows), layer.wk.record(r, d.xn.b, d.k.b, rows),
		layer.wv.record(r, d.xn.b, d.v_.b, rows))
	e = firstErr(e, b.recordLoRA(r, ll.qkv, d.xn.b, rows, map[string]buffer{"q": d.q.b, "k": d.k.b, "v": d.v_.b}))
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
	if e != nil {
		return e
	}
	return b.recordLoRAAttentionFFN(r, attention, index, layer, rows, states, tiledPrefill, q, k, v, qStride, kvStride, kOff, vOff)
}

// recordLoRAAttentionFFN records attention over the projected q/k/v and the
// rest of the layer with its adapter deltas.
func (b *batchedMetalDecoder) recordLoRAAttentionFFN(r recorder, attention metalBatchAttention, index int, layer block, rows int,
	states []uint32, tiledPrefill bool, q, k, v buffer, qStride, kvStride, kOff, vOff int) error {
	d, ll := b.model, b.lora.layers[index]
	if err := recordBarrier(r); err != nil {
		return err
	}
	if b.paged != nil {
		paged, ok := r.(metalPagedAttention)
		if !ok {
			return fmt.Errorf("nlp/gpu: Metal recorder lacks paged binary16 attention")
		}
		if err := paged.RecordPagedAttentionF16KV(q, k, v, d.rotaryInverseFor(layer), d.attn.b, b.paged.table, b.paged.slabs[index], states,
			d.h, d.kvH, d.dk, d.rotaryDim, qStride, kvStride, kOff, vOff, b.paged.stride, layer.attentionWindow, d.posDiv, d.scale, d.rotaryGain, layer.ropeInterleaved, tiledPrefill); err != nil {
			return err
		}
	} else if err := attention.RecordBatchedAttentionF16KV(q, k, v, d.rotaryInverseFor(layer), layer.kC, layer.vC, d.attn.b, states,
		d.h, d.kvH, d.dk, d.rotaryDim, qStride, kvStride, kOff, vOff, layer.attentionWindow, d.posDiv, d.scale, d.rotaryGain, layer.ropeInterleaved, tiledPrefill); err != nil {
		return err
	}
	// ao = attn·(Wo + ΔWo), then dx += ao and xn2 = norm(dx), fused when the
	// recorder can.
	err := firstErr(recordBarrier(r), layer.wo.record(r, d.attn.b, d.ao.b, rows),
		b.recordLoRA(r, ll.o, d.attn.b, rows, map[string]buffer{"o": d.ao.b}), recordBarrier(r))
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
		b.recordLoRA(r, ll.gateUp, d.xn2.b, rows, map[string]buffer{"gate": d.gate.b, "up": d.up.b}), recordBarrier(r), d.binElem(r, d.gate.b, d.up.b, d.gate.b, binarySwiGLU, rows, d.hidden))
	// dx += swiglu·Wdown, then dx += swiglu·ΔWdown. Both add into dx, so a
	// barrier separates them.
	if err = firstErr(err, recordBarrier(r)); err != nil {
		return err
	}
	if q, ok := layer.wD.(quantLinear); ok {
		if err := q.accumulate(r, d.gate.b, d.dx.b, rows); err != gpudecode.ErrQuantAccUnsupported {
			return firstErr(err, recordBarrier(r), b.recordLoRA(r, ll.down, d.gate.b, rows, map[string]buffer{"down": d.dx.b}), recordBarrier(r))
		}
	}
	return firstErr(layer.wD.record(r, d.gate.b, d.mo.b, rows),
		b.recordLoRA(r, ll.down, d.gate.b, rows, map[string]buffer{"down": d.mo.b}), recordBarrier(r),
		d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d), recordBarrier(r))
}

func (l *metalLoRA) release() {
	if l == nil {
		return
	}
	for _, ll := range l.layers {
		for _, g := range []*loraGroup{ll.qkv, ll.qkvFused, ll.o, ll.gateUp, ll.down} {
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
	for _, o := range g.outs {
		o.b.Release()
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
	var sb strings.Builder
	for _, v := range scales {
		sb.WriteString(strconv.FormatUint(uint64(math.Float32bits(v)), 16))
		sb.WriteByte(',')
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
