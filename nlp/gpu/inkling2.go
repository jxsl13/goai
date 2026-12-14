package gpu

import (
	"errors"
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/inkling2"
)

type inklingMetalStages interface {
	recorder
	f16KVRecorder
	InklingDepthMix(current, bank, queries, out buffer, width, blocks, rows int) error
	InklingHeadTransform(values, gain buffer, heads, width int, clip, eps, scale float32) error
	InklingConvolution(input, filters, dynamic, history, out buffer, width, taps, heads, pos int) error
	InklingControl(current, message, gain, forget buffer, width int) error
	InklingLogitCap(logits buffer, width int, cap float32) error
	MHARelative128(q, r, k, v, bias, sink, out buffer, heads, kvHeads, relativeDim, relativeRows, firstPos, rows, capacity, window int, scale float32) error
	SiTUExperts(x, logits, dst buffer, weights qweight, rows, topK int, scale, beta, linearBeta float32) error
}

type inklingMetalFactory interface {
	MapDecodeWeight(*gguf.RawFileHandle, string) (qweight, error)
	MapDecodeSiTUExperts(*gguf.RawFileHandle, [5]string) (qweight, error)
}

type inklingMetalLayer struct {
	q, k, v, out, gate, relative, sink, kTaps, vTaps, router, experts qweight
	norm                                                              [3]buffer
	qGain, relativeGain, relativeBias                                 buffer
	kConv, vConv, outConv, ffnConv                                    buffer
	attentionQuery, ffnQuery, ffnNorm, messageQuery                   buffer
	controls                                                          [4][3]qweight
}

type inklingMetalState struct {
	key, value buffer
	conv       [4]buffer
	capacity   int
}

type inklingMetalScratch struct {
	cur, prelude, previousOutput, blocks, previousBlocks buffer
	messageRows, message, mixed                          buffer
	controlPair, controlNorm, controlRank, gain, forget  buffer
	input                                                [3]buffer
	q, k, v, r, kvTaps, attention, gate, sink            buffer
	residual, ffnIn, ffnOut, router, logits              buffer
}

type inklingMetalDecoder struct {
	model                                      *inkling2.Model
	ops                                        backendOps
	context, next                              int
	layers                                     []inklingMetalLayer
	state                                      []inklingMetalState
	scratch                                    inklingMetalScratch
	embeddingNorm, finalNorm, finalQuery, unit buffer
	output                                     qweight
	host                                       []float32
	buffers                                    []buffer
	weights                                    []qweight
}

func newInkling2Metal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	mapper, ok := dev.(inklingMetalFactory)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal factory lacks mapped Inkling expert support")
	}
	model, err := inkling2.Load(raw)
	if err != nil {
		return nil, err
	}
	// The checkpoint advertises a million tokens. A bounded default leaves
	// unified memory for its full-attention layers as well as model weights.
	if limit <= 0 {
		limit = 8192
	}
	limit = min(limit, model.Layout.Context)
	memory, err := inklingMemoryProfile(raw, model)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	if _, err := memory.fitContext(limit, model.Layout.Context, 1, kvF16, budget, known, 0); err != nil {
		return nil, err
	}
	ops := metalOpsWithPool(dev, dev.NewDecodeRecorderPool())
	d := &inklingMetalDecoder{model: model, ops: ops, context: limit, host: make([]float32, model.Layout.Dim)}
	if err := d.load(raw, mapper, dev.NewDecodeF16KVBuffer); err != nil {
		_ = d.close()
		return nil, err
	}
	engine := &generation.EagerDecode{Vocab: model.Layout.Vocab, Context: limit, Step: d.step, Close: d.close}
	return &Decoder{ops: ops, eager: engine, v: engine.Vocab, maxLen: engine.Context, logits: new(bufSlot)}, nil
}

func (d *inklingMetalDecoder) load(raw *gguf.RawFileHandle, mapper inklingMetalFactory, newKV func(int) (buffer, error)) error {
	c := d.model.Layout
	var err error
	put := func(dst *buffer, values []float32) {
		if err != nil || len(values) == 0 {
			return
		}
		*dst, err = d.ops.newBuffer(values)
		if err == nil {
			d.buffers = append(d.buffers, *dst)
		}
	}
	zero := func(dst *buffer, length int) {
		if err != nil {
			return
		}
		if length < 1 || length > math.MaxInt32/4 {
			err = fmt.Errorf("nlp/gpu: Inkling Float32 buffer size %d exceeds Metal limits", length)
			return
		}
		if d.ops.newZeroBuffer != nil {
			*dst, err = d.ops.newZeroBuffer(length)
		} else {
			*dst, err = d.ops.newBuffer(make([]float32, length))
		}
		if err == nil {
			d.buffers = append(d.buffers, *dst)
		}
	}
	project := func(dst *qweight, p inkling2.Projection) {
		if err != nil || len(p.Shape) == 0 {
			return
		}
		n, k := p.Shape[0], p.Shape[1]
		// The output head omits padded logits. Other projections can map the full GGUF tensor.
		if source := raw.Tensors[p.Name]; source.Shape.Equal(p.Shape) {
			*dst, err = mapper.MapDecodeWeight(raw, p.Name)
		} else if resident, ok := mapper.(interface {
			MapQuant([]byte, int, uint32, int, int) (backend.ResidentWeight, error)
		}); ok {
			pages, offset, _ := raw.MappedTensorPages(p.Name)
			*dst, err = resident.MapQuant(pages, offset, p.GGType, n, k)
		} else {
			err = backend.ErrQuantUnsupported
		}
		if errors.Is(err, backend.ErrQuantUnsupported) {
			*dst, err = d.ops.uploadQWeight(p.Data, p.GGType, n, k)
		}
		if err == nil {
			d.weights = append(d.weights, *dst)
		} else {
			err = fmt.Errorf("nlp/gpu: Inkling %s: %w", p.Name, err)
		}
	}
	put(&d.embeddingNorm, d.model.EmbeddingNorm)
	put(&d.finalNorm, d.model.OutputNorm)
	put(&d.finalQuery, d.model.OutputQuery)
	unit := make([]float32, c.Dim)
	for i := range unit {
		unit[i] = 1
	}
	put(&d.unit, unit)
	project(&d.output, d.model.Output)
	d.layers = make([]inklingMetalLayer, len(d.model.Layers))
	for i, src := range d.model.Layers {
		cfg := c.Physical[i]
		l := &d.layers[i]
		for _, p := range []struct {
			dst *qweight
			src inkling2.Projection
		}{
			{&l.q, src.Q}, {&l.k, src.K}, {&l.v, src.V}, {&l.out, src.Out}, {&l.gate, src.Gate}, {&l.relative, src.Relative},
			{&l.sink, src.Sink}, {&l.kTaps, src.KTaps}, {&l.vTaps, src.VTaps}, {&l.router, src.Router},
		} {
			project(p.dst, p.src)
		}
		for _, b := range []struct {
			dst *buffer
			src []float32
		}{
			{&l.norm[0], src.Norm[0]}, {&l.qGain, src.QGain}, {&l.relativeGain, src.RelativeGain}, {&l.relativeBias, src.RelativeBias},
			{&l.kConv, src.KConv}, {&l.vConv, src.VConv}, {&l.outConv, src.OutConv}, {&l.ffnConv, src.FFNConv},
			{&l.attentionQuery, src.AttentionQuery}, {&l.ffnQuery, src.FFNQuery}, {&l.ffnNorm, src.FFNNorm}, {&l.messageQuery, src.MessageQuery},
		} {
			put(b.dst, b.src)
		}
		if cfg.Window == 0 {
			put(&l.norm[1], src.Norm[1])
			put(&l.norm[2], src.Norm[2])
		} else {
			l.norm[1], l.norm[2] = l.norm[0], l.norm[0]
		}
		for i, control := range src.Controls {
			project(&l.controls[i][0], control.Down)
			project(&l.controls[i][1], control.Gain)
			project(&l.controls[i][2], control.Forget)
		}
		if err != nil {
			return err
		}
		l.experts, err = mapper.MapDecodeSiTUExperts(raw, src.ExpertNames)
		if err != nil {
			return fmt.Errorf("nlp/gpu: Inkling layer %d: %w", i, err)
		}
		d.weights = append(d.weights, l.experts)
	}
	d.state = make([]inklingMetalState, len(c.Visits))
	for _, visit := range c.Visits {
		s := &d.state[visit.CacheSlot]
		cfg := c.Physical[visit.Layer]
		s.capacity = d.context
		if cfg.Window > 0 {
			s.capacity = min(s.capacity, cfg.Window)
		}
		width := cfg.KVHeads * 128
		if s.capacity > math.MaxInt32/2/width {
			return fmt.Errorf("nlp/gpu: Inkling context %d exceeds the Metal key/value buffer limit", d.context)
		}
		for _, dst := range []*buffer{&s.key, &s.value} {
			*dst, err = newKV(s.capacity * width)
			if err != nil {
				return err
			}
			d.buffers = append(d.buffers, *dst)
		}
		for i, w := range []int{width, width, c.Dim, c.Dim} {
			zero(&s.conv[i], w*(c.ConvTaps-1))
		}
		if err != nil {
			return err
		}
	}
	d.allocateScratch(zero)
	return err
}

func validateInklingMetalLayout(c inkling2.Layout) error {
	if c.Dim > math.MaxInt32/2 || c.GateRank > math.MaxInt32 || c.Vocab > math.MaxInt32 || c.Experts > 256 || c.RelativeDim > 32 {
		return fmt.Errorf("nlp/gpu: unsupported Inkling Metal geometry")
	}
	for i, cfg := range c.Physical {
		if cfg.HeadDim != 128 || cfg.Heads > math.MaxInt32/128 || cfg.KVHeads > math.MaxInt32/128 {
			return fmt.Errorf("nlp/gpu: Inkling layer %d requires supported 128-wide heads", i)
		}
	}
	return nil
}

// allocateScratch describes the same Float32 workspaces for allocation and
// for the host's working-set estimate.
func (d *inklingMetalDecoder) allocateScratch(zero func(*buffer, int)) {
	c := d.model.Layout
	var qWidth, kvWidth, relativeWidth, headCount, tapWidth int
	for _, cfg := range c.Physical {
		qWidth, kvWidth = max(qWidth, cfg.Heads*cfg.HeadDim), max(kvWidth, cfg.KVHeads*cfg.HeadDim)
		relativeWidth, headCount = max(relativeWidth, cfg.Heads*c.RelativeDim), max(headCount, cfg.Heads)
		tapWidth = max(tapWidth, cfg.KVHeads*c.ConvTaps)
	}
	s := &d.scratch
	for _, dst := range []*buffer{&s.cur, &s.prelude, &s.previousOutput, &s.message, &s.gain, &s.forget, &s.input[0], &s.input[1], &s.input[2], &s.residual, &s.ffnIn, &s.ffnOut} {
		zero(dst, c.Dim)
	}
	depth := (c.Layers + c.ResidualBlock - 1) / c.ResidualBlock
	zero(&s.blocks, depth*c.Dim)
	zero(&s.previousBlocks, depth*c.Dim)
	zero(&s.messageRows, 4*c.Dim)
	zero(&s.mixed, 3*c.Dim)
	zero(&s.controlPair, 2*c.Dim)
	zero(&s.controlNorm, 2*c.Dim)
	zero(&s.controlRank, c.GateRank)
	for _, dst := range []*buffer{&s.q, &s.attention, &s.gate} {
		zero(dst, qWidth)
	}
	zero(&s.k, kvWidth)
	zero(&s.v, kvWidth)
	zero(&s.r, relativeWidth)
	zero(&s.kvTaps, tapWidth)
	zero(&s.sink, headCount)
	zero(&s.router, c.Experts)
	zero(&s.logits, c.Vocab)
}

func (d *inklingMetalDecoder) close() error {
	for _, b := range d.buffers {
		b.Release()
	}
	var err error
	for _, w := range d.weights {
		err = errors.Join(err, w.Close())
	}
	d.buffers, d.weights = nil, nil
	return err
}

type inklingCommands struct {
	r   inklingMetalStages
	err error
}

func (cmd *inklingCommands) record(fn func() error) {
	if cmd.err != nil {
		return
	}
	if cmd.err = recordBarrier(cmd.r); cmd.err == nil {
		cmd.err = fn()
	}
}

func (cmd *inklingCommands) project(w qweight, x, out buffer) {
	cmd.record(func() error { return cmd.r.QMatMulResident(x, w, out, 1) })
}
func (cmd *inklingCommands) copy(src buffer, srcOff int, dst buffer, dstOff, n int) {
	cmd.record(func() error { return cmd.r.Blit(src, srcOff, dst, dstOff, n) })
}
func (cmd *inklingCommands) norm(x, g, out buffer, rows, dim int, eps float32) {
	cmd.record(func() error { return cmd.r.RMSNorm(x, g, out, rows, dim, eps) })
}
func (cmd *inklingCommands) binary(a, b, out buffer, op, n int) {
	cmd.record(func() error { return cmd.r.(binaryNRecorder).BinaryN(a, b, out, op, n) })
}
func (cmd *inklingCommands) mix(cur, bank, query, out buffer, width, count, rows int) {
	cmd.record(func() error { return cmd.r.InklingDepthMix(cur, bank, query, out, width, count, rows) })
}

func (d *inklingMetalDecoder) applyControl(cmd *inklingCommands, x buffer, weights [3]qweight, message int) {
	c, s := d.model.Layout, &d.scratch
	cmd.copy(s.messageRows, message*c.Dim, s.message, 0, c.Dim)
	cmd.copy(x, 0, s.controlPair, 0, c.Dim)
	cmd.copy(s.message, 0, s.controlPair, c.Dim, c.Dim)
	cmd.norm(s.controlPair, d.unit, s.controlNorm, 2, c.Dim, 1e-6)
	cmd.project(weights[0], s.controlNorm, s.controlRank)
	cmd.project(weights[1], s.controlRank, s.gain)
	cmd.project(weights[2], s.controlRank, s.forget)
	cmd.record(func() error { return cmd.r.InklingControl(x, s.message, s.gain, s.forget, c.Dim) })
}

func (d *inklingMetalDecoder) recordAttention(cmd *inklingCommands, visit inkling2.Visit, pos, blocks int, tau float32, messages bool) {
	c, s := d.model.Layout, &d.scratch
	a, l, state := c.Physical[visit.Layer], &d.layers[visit.Layer], &d.state[visit.CacheSlot]
	mixRows := 3
	if a.Window > 0 {
		mixRows = 1
	}
	if l.attentionQuery != nil {
		cmd.mix(s.cur, s.blocks, l.attentionQuery, s.mixed, c.Dim, blocks, mixRows)
	}
	inputs := s.input
	for i, x := range inputs {
		if a.Window > 0 && !messages && i > 0 {
			inputs[i] = inputs[0]
			continue
		}
		if l.attentionQuery == nil {
			cmd.copy(s.cur, 0, x, 0, c.Dim)
		} else {
			cmd.copy(s.mixed, min(i, mixRows-1)*c.Dim, x, 0, c.Dim)
		}
		if messages {
			d.applyControl(cmd, x, l.controls[i], i)
		}
		cmd.norm(x, l.norm[i], x, 1, c.Dim, c.Eps)
	}
	cmd.project(l.q, inputs[0], s.q)
	cmd.project(l.k, inputs[1], s.k)
	cmd.project(l.v, inputs[2], s.v)
	cmd.project(l.relative, inputs[0], s.r)
	cmd.project(l.sink, inputs[0], s.sink)
	kvWidth := a.KVHeads * 128
	for i, filter := range []buffer{l.kConv, l.vConv} {
		value, taps, input := s.k, l.kTaps, inputs[1]
		if i == 1 {
			value, taps, input = s.v, l.vTaps, inputs[2]
		}
		var dynamic buffer
		if taps != nil {
			cmd.project(taps, input, s.kvTaps)
			dynamic = s.kvTaps
		}
		cmd.record(func() error {
			return cmd.r.InklingConvolution(value, filter, dynamic, state.conv[i], value, kvWidth, c.ConvTaps, a.KVHeads, pos)
		})
	}
	if a.Window > 0 {
		tau = 1
	}
	cmd.record(func() error { return cmd.r.InklingHeadTransform(s.q, l.qGain, a.Heads, 128, c.QKClip, 0, tau) })
	cmd.record(func() error { return cmd.r.InklingHeadTransform(s.k, nil, a.KVHeads, 128, c.QKClip, 0, 1) })
	cmd.record(func() error { return cmd.r.InklingHeadTransform(s.v, nil, a.KVHeads, 128, 0, c.Eps, 1) })
	cmd.record(func() error {
		return cmd.r.InklingHeadTransform(s.r, l.relativeGain, a.Heads, c.RelativeDim, c.RelativeClip, 0, tau)
	})
	kvAt := (pos % state.capacity) * kvWidth
	cmd.record(func() error {
		return cmd.r.Copy2DF32ToF16Pair(s.k, 0, kvWidth, s.v, 0, kvWidth, state.key, kvAt, kvWidth, state.value, kvAt, kvWidth, 1, kvWidth)
	})
	cmd.record(func() error {
		return cmd.r.MHARelative128(s.q, s.r, state.key, state.value, l.relativeBias, s.sink, s.attention,
			a.Heads, a.KVHeads, c.RelativeDim, a.RelativeRows, pos, 1, state.capacity, min(a.Window, state.capacity), 1/float32(math.Sqrt(128)))
	})
	cmd.project(l.gate, inputs[0], s.gate)
	cmd.record(func() error { return cmd.r.Unary(s.gate, s.gate, unarySigmoid) })
	cmd.binary(s.gate, s.attention, s.attention, binaryMul, a.Heads*128)
	cmd.project(l.out, s.attention, s.residual)
	cmd.record(func() error {
		return cmd.r.InklingConvolution(s.residual, l.outConv, nil, state.conv[2], s.residual, c.Dim, c.ConvTaps, 0, pos)
	})
}

func (d *inklingMetalDecoder) recordFFN(cmd *inklingCommands, visit inkling2.Visit, pos, blocks int, messages bool) {
	c, s := d.model.Layout, &d.scratch
	a, l, state := c.Physical[visit.Layer], &d.layers[visit.Layer], &d.state[visit.CacheSlot]
	cmd.mix(s.residual, s.blocks, l.ffnQuery, s.ffnIn, c.Dim, blocks, 1)
	if messages {
		d.applyControl(cmd, s.ffnIn, l.controls[3], 3)
	}
	cmd.norm(s.ffnIn, l.ffnNorm, s.ffnIn, 1, c.Dim, c.Eps)
	cmd.project(l.router, s.ffnIn, s.router)
	cmd.record(func() error {
		return cmd.r.SiTUExperts(s.ffnIn, s.router, s.ffnOut, l.experts, 1, a.TopK, c.ExpertScale, c.SituBeta, c.SituLinearBeta)
	})
	cmd.record(func() error {
		return cmd.r.InklingConvolution(s.ffnOut, l.ffnConv, nil, state.conv[3], s.ffnOut, c.Dim, c.ConvTaps, 0, pos)
	})
	cmd.binary(s.residual, s.ffnOut, s.cur, binaryAdd, c.Dim)
}

func (d *inklingMetalDecoder) recordToken(cmd *inklingCommands, pos int, logits bool) {
	c, s := d.model.Layout, &d.scratch
	cmd.norm(s.cur, d.embeddingNorm, s.cur, 1, c.Dim, c.Eps)
	tau := float32(1)
	if pos+1 > c.LogFloor {
		tau += c.LogAlpha * float32(math.Log(float64(pos+1)/float64(c.LogFloor)))
	}
	blocks, preludeBlocks, previousBlocks := 0, 0, 0
	for _, visit := range c.Visits {
		if visit.Layer == c.CoreStart {
			if visit.Pass == 0 {
				cmd.copy(s.cur, 0, s.prelude, 0, c.Dim)
				preludeBlocks = blocks
			} else {
				previousBlocks = blocks - preludeBlocks - 1
				if previousBlocks > 0 {
					cmd.copy(s.blocks, (preludeBlocks+1)*c.Dim, s.previousBlocks, 0, previousBlocks*c.Dim)
				}
				cmd.copy(s.cur, 0, s.previousOutput, 0, c.Dim)
				cmd.copy(s.prelude, 0, s.cur, 0, c.Dim)
				blocks = preludeBlocks
			}
		}
		if visit.Pass > 0 {
			cmd.mix(s.previousOutput, s.previousBlocks, d.layers[visit.Layer].messageQuery, s.messageRows, c.Dim, previousBlocks, 4)
		}
		d.recordAttention(cmd, visit, pos, blocks, tau, visit.Pass > 0)
		if visit.Layer%c.ResidualBlock == 0 {
			cmd.norm(s.cur, d.unit, s.mixed, 1, c.Dim, 1e-6)
			cmd.copy(s.mixed, 0, s.blocks, blocks*c.Dim, c.Dim)
			blocks++
		} else {
			cmd.binary(s.cur, s.residual, s.residual, binaryAdd, c.Dim)
		}
		d.recordFFN(cmd, visit, pos, blocks, visit.Pass > 0)
	}
	if logits {
		cmd.mix(s.cur, s.blocks, d.finalQuery, s.ffnIn, c.Dim, blocks, 1)
		cmd.norm(s.ffnIn, d.finalNorm, s.ffnIn, 1, c.Dim, c.Eps)
		cmd.project(d.output, s.ffnIn, s.logits)
		if c.Cap > 0 {
			cmd.record(func() error { return cmd.r.InklingLogitCap(s.logits, c.Vocab, c.Cap) })
		}
	}
}

func (d *inklingMetalDecoder) step(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	if pos < 0 || pos > d.context || len(tokens) > d.context-pos {
		return fmt.Errorf("nlp/gpu: Inkling input exceeds context %d", d.context)
	}
	c := d.model.Layout
	if !cacheOnly && len(tokens) != 0 {
		rows := len(tokens)
		if lastOnly {
			rows = 1
		}
		if len(out)/c.Vocab < rows {
			return fmt.Errorf("nlp/gpu: Inkling logits destination has %d floats, want %d", len(out), rows*c.Vocab)
		}
	}
	for _, id := range tokens {
		if uint(id) >= uint(c.Vocab) {
			return fmt.Errorf("nlp/gpu: Inkling token %d is outside vocabulary", id)
		}
	}
	if pos == 0 {
		d.next = 0
	}
	if pos != d.next {
		return fmt.Errorf("nlp/gpu: Inkling requires an append at %d or a reset at zero, got %d", d.next, pos)
	}
	for i, token := range tokens {
		want := !cacheOnly && (!lastOnly || i == len(tokens)-1)
		if err := d.model.Embedding.GatherRowsF32(d.host, []int{token}); err != nil {
			return err
		}
		if err := d.scratch.cur.UploadF32(d.host); err != nil {
			return err
		}
		r, err := d.ops.newRecorder()
		if err != nil {
			return err
		}
		native, ok := r.(inklingMetalStages)
		if !ok {
			r.Free()
			return fmt.Errorf("nlp/gpu: Metal recorder lacks Inkling stages")
		}
		if _, ok := r.(binaryNRecorder); !ok {
			r.Free()
			return fmt.Errorf("nlp/gpu: Metal recorder lacks bounded elementwise operations")
		}
		cmd := &inklingCommands{r: native}
		d.recordToken(cmd, pos+i, want)
		if cmd.err == nil {
			cmd.err = r.Finish()
		}
		r.Free()
		if cmd.err != nil {
			d.next = -1
			return cmd.err
		}
		d.next++
		if want {
			at := i * c.Vocab
			if lastOnly {
				at = 0
			}
			logits := out[at:][:c.Vocab]
			if err := d.scratch.logits.DownloadF32(logits); err != nil {
				return err
			}
		}
	}
	return nil
}

func inklingMemoryProfile(raw *gguf.RawFileHandle, model *inkling2.Model) (ModelMemory, error) {
	c := model.Layout
	if err := validateInklingMetalLayout(c); err != nil {
		return ModelMemory{}, err
	}
	m := newMemoryProfile(raw, len(c.Physical))
	m.TrainedContext = c.Context
	var fullKVHeads int
	for _, visit := range c.Visits {
		layer := c.Physical[visit.Layer]
		if layer.Window == 0 {
			fullKVHeads += layer.KVHeads
		} else {
			m.windowKV = append(m.windowKV, windowKVMemory{maxTokens: layer.Window,
				bytesPerToken: 4 * int64(layer.KVHeads) * int64(layer.HeadDim)})
		}
		width := int64(layer.KVHeads) * int64(layer.HeadDim)
		m.StatePerStream += 8 * (width + int64(c.Dim)) * int64(c.ConvTaps-1)
	}
	attention := 1
	if fullKVHeads == 0 {
		attention = 0
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(max(1, fullKVHeads), 128, attention, false)
	if err != nil {
		return ModelMemory{}, err
	}
	// The generated unit normalization vector is not in the checkpoint.
	m.FixedScratch = 4 * int64(c.Dim)
	d := inklingMetalDecoder{model: model}
	d.allocateScratch(func(_ *buffer, length int) {
		m.FixedScratch += 4 * int64(length)
	})
	return m, nil
}
