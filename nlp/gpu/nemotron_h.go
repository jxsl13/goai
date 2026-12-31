package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/nemotronh"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

const (
	nemotronChunkRows = 512
	// Bound the extra device memory even when the server allows many checkpoints.
	nemotronPeriodicLimit = 2
	// Leave one 64-row projection tile for an edited suffix. Reserve
	// the extra state only for prompts that can skip at least three tiles.
	nemotronBranchRows = 64
	nemotronBranchMin  = 4 * nemotronBranchRows
)

type metalNemotronH struct {
	decoder           *Decoder
	layers            []metalNemotronLayer
	scratch           [4]growBuffer
	zero              growBuffer
	widths            [4]int
	position, history int
	snapshotBytes     int64
	failed            bool
}

type metalNemotronLayer struct {
	block     block
	mixer     *metalNemotronMixer
	attention *metalNemotronAttention
	ffn       *metalNemotronFFN
	moe       *metalNemotronMoE
}

type metalNemotronMixer struct {
	in, out                    linear
	stateFloats, historyFloats int
	args                       gpudecode.Mamba2Buffers
	shape                      gpudecode.Mamba2Geometry
}

type metalNemotronAttention struct {
	heads, kvHeads int
}

type metalNemotronFFN struct {
	up, down         linear
	upBias, downBias buffer
	hidden           int
}

type metalNemotronMoE struct {
	router, latentDown, latentUp linear
	bank                         qweight
	bias                         buffer
	shared                       *metalNemotronFFN
	topK                         int
	normalize                    bool
	scale                        float32
}

type nemotronExpertRecorder interface {
	MoEAddSquaredReLU(x, logits, residual, selectionBias buffer, weights qweight, rows, topK int,
		normalize bool, scale float32) error
}

func newNemotronHMetal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	model, w, err := loadNemotronHMetalWeights(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	if limit < 0 || limit > w.Context || (!compactKVHead(w.HeadDim) && w.HeadDim > maxF32AttentionHead) {
		return nil, fmt.Errorf("nlp/gpu: invalid Nemotron-H context %d or head width %d", limit, w.HeadDim)
	}
	if limit == 0 {
		limit = min(w.Context, 8192)
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	mapWeight, err := mappedMetalWeights(dev, raw)
	if err != nil {
		return nil, err
	}
	pool := dev.NewDecodeRecorderPool()
	ops := metalOpsWithPool(dev, func(concurrent bool) (recorder, error) {
		return uncachedMetalRecorder(pool(concurrent))
	})
	storage := kvF32
	if compactKVHead(w.HeadDim) {
		storage = kvF16
	}
	if err := setMetalKVStorage(&ops, dev, storage); err != nil {
		return nil, err
	}
	layout := nemotronHMetalLayoutFor(w)
	if layout.kvHeads > math.MaxInt32/w.HeadDim || limit > math.MaxInt32/layout.kvHeads/w.HeadDim {
		return nil, fmt.Errorf("nlp/gpu: Nemotron-H KV cache exceeds Metal indexing limits")
	}
	memory, err := nemotronHMemoryProfile(raw, w, layout)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	if _, err := memory.fitContext(limit, w.Context, 1, storage, budget, known, 0); err != nil {
		return nil, err
	}
	cfg := nlp.LlamaConfig{Vocab: w.Embedding.Shape[0], Dim: w.Dim, Heads: layout.heads,
		KVHeads: layout.kvHeads, Layers: len(w.Layers), Hidden: layout.hidden, Ctx: limit, Eps: w.Norm.Eps}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, w.HeadDim)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = storage, w.Embedding, !layout.packed
	m := &metalNemotronH{decoder: d, layers: make([]metalNemotronLayer, len(w.Layers)), widths: layout.widths, snapshotBytes: layout.snapshotBytes}
	mk := d.mkBuf(&err)
	makeKV := d.mkKVBuf(mk, &err)
	upload := d.loadMappedProjection(mapWeight, &err)
	vector := func(t *tensor.Tensor) buffer {
		if t == nil {
			return nil
		}
		data := t.Cast(tensor.F32).Contiguous()
		return mk(data.Storage().F32()[data.Offset():][:data.Numel()]).b
	}
	zero := func(n int) buffer {
		if err != nil {
			return nil
		}
		var b buffer
		b, err = d.ops.scratchBuffer(n)
		if err == nil {
			d.all = append(d.all, b)
		}
		return b
	}
	ffn := func(weights *nemotronh.FFN) *metalNemotronFFN {
		if weights == nil {
			return nil
		}
		return &metalNemotronFFN{up: upload(weights.Up), down: upload(weights.Down),
			upBias: vector(weights.UpBias), downBias: vector(weights.DownBias), hidden: weights.Up.Out}
	}
	for i, l := range w.Layers {
		layer := &m.layers[i]
		b := &layer.block
		b.gAttn = vector(l.Norm.Gamma)
		switch {
		case l.Mixer != nil:
			v := l.Mixer
			if v.StateWidth != 128 || v.HeadWidth%8 != 0 {
				err = fmt.Errorf("nlp/gpu: Nemotron-H layer %d has unsupported SSD shape %dx%d", i, v.StateWidth, v.HeadWidth)
				break
			}
			inner := v.Heads * v.HeadWidth
			state, history := inner*v.StateWidth, (v.Taps-1)*(inner+2*v.Groups*v.StateWidth)
			layer.mixer = &metalNemotronMixer{
				in: upload(v.In), out: upload(v.Out),
				stateFloats: state, historyFloats: history,
				shape: gpudecode.Mamba2Geometry{Heads: v.Heads, HeadWidth: v.HeadWidth, Groups: v.Groups, Taps: v.Taps, Epsilon: v.Epsilon},
				args: gpudecode.Mamba2Buffers{Filter: vector(v.Filter), Bias: vector(v.Bias),
					History: zero(history), NextHistory: zero(history), State: zero(state),
					Decay: vector(v.A), Skip: vector(v.Skip), DeltaBias: vector(v.DeltaBias), Gain: vector(v.Gain)},
			}
		case l.Attention != nil:
			a := l.Attention
			layer.attention = &metalNemotronAttention{heads: a.Heads, kvHeads: a.KVHeads}
			if a.Packed != nil {
				b.wqkv, b.qkvBias = upload(a.Packed), vector(a.PackedBias)
			} else {
				b.wq, b.wk, b.wv = upload(a.Q), upload(a.K), upload(a.V)
				b.qBias, b.kBias, b.vBias = vector(a.SeparateBias[0]), vector(a.SeparateBias[1]), vector(a.SeparateBias[2])
			}
			b.wo, b.oBias = upload(a.Out), vector(a.OutBias)
			n := limit * a.KVHeads * w.HeadDim
			b.kC, b.vC = makeKV(n), makeKV(n)
		case l.MoE != nil:
			v := l.MoE
			factory, ok := dev.(interface {
				MapDecodeSquaredReLUExperts(*gguf.RawFileHandle, string, string) (gpudecode.Weight, error)
			})
			if !ok {
				err = fmt.Errorf("nlp/gpu: Metal driver has no mapped squared-ReLU experts")
				break
			}
			p := fmt.Sprintf("blk.%d.ffn_", i)
			bank, e := factory.MapDecodeSquaredReLUExperts(raw, p+"up_exps.weight", p+"down_exps.weight")
			if e != nil {
				err = e
				break
			}
			d.qweights = append(d.qweights, bank)
			routed := &metalNemotronMoE{router: upload(v.Router), bank: bank, bias: mk(v.Bias).b, shared: ffn(v.Shared),
				topK: v.TopK, normalize: v.Normalize, scale: v.Scale}
			if v.LatentDown != nil {
				routed.latentDown, routed.latentUp = upload(v.LatentDown), upload(v.LatentUp)
			}
			layer.moe = routed
		default:
			layer.ffn = ffn(l.FFN)
		}
		if err != nil {
			d.Release()
			return nil, fmt.Errorf("nlp/gpu: Nemotron-H layer %d: %w", i, err)
		}
	}
	d.gFinal, d.out = mk(flat1D(w.Norm.Gamma)), upload(w.Head)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	d.nemotronH = m
	d.eager = &generation.EagerDecode{Vocab: cfg.Vocab, Context: limit, Step: m.step, Close: func() error {
		for i := range m.scratch {
			m.scratch[i].release()
		}
		m.zero.release()
		return nil
	}}
	return d, nil
}

func loadNemotronHMetalWeights(raw *gguf.RawFileHandle) (nlp.QuantModel, nemotronh.Weights, error) {
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, nemotronh.Weights{}, err
	}
	source, ok := model.(interface{ NemotronHWeights() nemotronh.Weights })
	if !ok {
		model.Close()
		return nil, nemotronh.Weights{}, fmt.Errorf("nlp/gpu: invalid Nemotron-H weights")
	}
	return model, source.NemotronHWeights(), nil
}

type nemotronHMetalLayout struct {
	heads, kvHeads, hidden    int
	totalKVHeads              int
	stateBytes, snapshotBytes int64
	packed                    bool
	widths                    [4]int
}

func nemotronHMetalLayoutFor(w nemotronh.Weights) nemotronHMetalLayout {
	layout := nemotronHMetalLayout{heads: 1, kvHeads: 1, hidden: 1}
	for _, layer := range w.Layers {
		if a := layer.Attention; a != nil {
			layout.heads = max(layout.heads, a.Heads)
			layout.kvHeads = max(layout.kvHeads, a.KVHeads)
			layout.totalKVHeads += a.KVHeads
			layout.packed = layout.packed || a.Packed != nil
		}
		if mixer := layer.Mixer; mixer != nil {
			inner := mixer.Heads * mixer.HeadWidth
			conv := int64(inner) + 2*int64(mixer.Groups)*int64(mixer.StateWidth)
			layout.hidden = max(layout.hidden, inner)
			layout.widths[0] = max(layout.widths[0], mixer.In.Out)
			history := int64(mixer.Taps-1) * conv
			state := int64(inner) * int64(mixer.StateWidth)
			layout.stateBytes += 4 * (state + 2*history)
			layout.snapshotBytes += 4 * (state + history)
		}
		if layer.FFN != nil {
			layout.hidden = max(layout.hidden, layer.FFN.Up.Out)
		}
		if moe := layer.MoE; moe != nil {
			layout.widths[1] = max(layout.widths[1], moe.Router.Out)
			if moe.Shared != nil {
				layout.hidden = max(layout.hidden, moe.Shared.Up.Out)
			}
			if moe.LatentDown != nil {
				layout.widths[2] = max(layout.widths[2], moe.LatentDown.Out)
				layout.widths[3] = layout.widths[2]
			}
		}
	}
	if layout.snapshotBytes > math.MaxInt32 {
		layout.snapshotBytes = 0
	}
	return layout
}

func (m *metalNemotronH) step(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	return m.stepWithCheckpoints(tokens, pos, lastOnly, cacheOnly, out, nil)
}

func (m *metalNemotronH) stepWithCheckpoints(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32, seq *singleSequence) error {
	vocab := m.decoder.v
	for start := 0; start < len(tokens); {
		end := min(start+nemotronChunkRows, len(tokens))
		cacheChunk := cacheOnly || lastOnly && end < len(tokens)
		output := out
		if cacheChunk {
			output = nil
		} else if !lastOnly && out != nil {
			output = out[start*vocab : end*vocab]
		}
		var save buffer
		var cut int
		if seq != nil {
			cut, save = seq.prepareNemotronCheckpoint(pos+start, pos+end)
		}
		if err := m.stepChunk(tokens[start:end], pos+start, lastOnly, cacheChunk, output, save, cut-(pos+start)); err != nil {
			if save != nil {
				save.Release()
			}
			return err
		}
		if save != nil {
			seq.commitNemotronCheckpoint(cut, save)
		}
		start = end
	}
	return nil
}

func (m *metalNemotronH) stepChunk(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32, snapshot buffer, cut int) error {
	d, rows := m.decoder, len(tokens)
	if pos != 0 && (m.failed || pos != m.position) {
		return fmt.Errorf("nlp/gpu: Nemotron-H position %d does not continue its decoder state", pos)
	}
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	var work [4]buffer
	for i, width := range m.widths {
		if width > 0 {
			if work[i], err = m.scratch[i].ensure(&d.ops, rows*width); err != nil {
				return err
			}
		}
	}
	host := d.batchEmbedHost(rows)
	if err := d.gatherEmbeddings(host, tokens); err != nil {
		return err
	}
	if err := d.dx.b.UploadF32(host); err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	offset := 0
	for i, l := range m.layers {
		if i == len(m.layers)-1 && l.mixer == nil && l.attention == nil {
			if cacheOnly {
				break
			}
			if lastOnly && rows > 1 {
				if err := firstErr(r.Blit(d.dx.b, (rows-1)*d.d, d.dx.b, 0, d.d), recordBarrier(r)); err != nil {
					return err
				}
				rows = 1
			}
		}
		if err := firstErr(d.recordAttnNorm(r, l.block, rows), recordBarrier(r)); err != nil {
			return err
		}
		switch {
		case l.mixer != nil:
			err = m.recordMixer(r, l.mixer, work[0], rows, pos == 0, snapshot, offset, cut)
			offset += l.mixer.stateFloats + l.mixer.historyFloats
		case l.attention != nil:
			err = m.recordAttention(r, l.block, l.attention, rows, pos)
		case l.moe != nil:
			err = m.recordExperts(r, l.moe, work, rows)
		default:
			err = m.recordFFN(r, l.ffn, rows)
		}
		if err := firstErr(err, recordBarrier(r)); err != nil {
			return fmt.Errorf("nlp/gpu: Nemotron-H layer %d: %w", i, err)
		}
	}
	logits := d.logits.b
	if !cacheOnly {
		if lastOnly && rows > 1 {
			if err := firstErr(r.Blit(d.dx.b, (rows-1)*d.d, d.dx.b, 0, d.d), recordBarrier(r)); err != nil {
				return err
			}
			rows = 1
		}
		logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, rows, d.v)
		if err != nil {
			return err
		}
		if err := firstErr(d.norm(r, d.dx.b, d.gFinal.b, nil, d.xn.b, rows), recordBarrier(r),
			d.recordLogits(r, logits, rows)); err != nil {
			return err
		}
	}
	if err := r.Finish(); err != nil {
		m.failed = true
		return err
	}
	m.position, m.history, m.failed = pos+len(tokens), 1-m.history, false
	if len(out) > 0 {
		return logits.DownloadF32(out)
	}
	return nil
}

func (m *metalNemotronH) recordMixer(r recorder, l *metalNemotronMixer, packed buffer, rows int, reset bool, snapshot buffer, offset, cut int) error {
	d := m.decoder
	mixer, ok := r.(gpudecode.Mamba2Mixer)
	if !ok {
		return missingRecorderFeature(d.ops.name, "Mamba-2 chunk mixer")
	}
	args, shape := l.args, l.shape
	if m.history != 0 {
		args.History, args.NextHistory = args.NextHistory, args.History
	}
	args.Projected, args.Output = packed, d.gate.b
	shape.Rows, shape.Reset = rows, reset
	if err := firstErr(l.in.record(r, d.xn.b, packed, rows), recordBarrier(r)); err != nil {
		return err
	}
	var err error
	if snapshot != nil {
		capture, ok := r.(interface {
			Mamba2MixCheckpoint(gpudecode.Mamba2Buffers, gpudecode.Mamba2Geometry, buffer, int, int) error
		})
		if !ok {
			return missingRecorderFeature(d.ops.name, "Mamba-2 intermediate checkpoint")
		}
		err = capture.Mamba2MixCheckpoint(args, shape, snapshot, offset, cut)
	} else {
		err = mixer.Mamba2Mix(args, shape)
	}
	return firstErr(err, recordBarrier(r), l.out.recordAdd(r, d.gate.b, d.mo.b, d.dx.b, rows, d.d))
}

func (m *metalNemotronH) recordAttention(r recorder, b block, a *metalNemotronAttention, rows, pos int) error {
	d := m.decoder
	heads, kvHeads, qDim, kvDim := d.h, d.kvH, d.qDim, d.kvDim
	d.h, d.kvH, d.qDim, d.kvDim = a.heads, a.kvHeads, a.heads*d.dk, a.kvHeads*d.dk
	defer func() { d.h, d.kvH, d.qDim, d.kvDim = heads, kvHeads, qDim, kvDim }()
	if b.wqkv != nil {
		stride := d.qDim + 2*d.kvDim
		if err := firstErr(d.recordQKVProjWith(r, b.wqkv, b.qkvBias, rows), recordBarrier(r),
			r.Copy2D(d.qkv.b, 0, stride, d.q.b, 0, d.qDim, rows, d.qDim),
			d.recordKVPairCopy2D(r, d.qkv.b, d.qDim, stride, d.qkv.b, d.qDim+d.kvDim, stride,
				b.kC, b.vC, pos*d.kvDim, d.kvDim, rows, d.kvDim)); err != nil {
			return err
		}
	} else {
		if err := firstErr(d.recordSeparateQKV(r, b, rows), recordBarrier(r),
			d.recordKVPairCopy2D(r, d.k.b, 0, d.kvDim, d.v_.b, 0, d.kvDim, b.kC, b.vC, pos*d.kvDim, d.kvDim, rows, d.kvDim)); err != nil {
			return err
		}
	}
	return firstErr(recordBarrier(r), d.recordMHAStorage(r, nil, d.q.b, b.kC, b.vC, d.attn.b, nil, rows, pos+rows, 0, d.kvStorage),
		recordBarrier(r), d.recordOProj(r, b, rows))
}

func (m *metalNemotronH) recordFFN(r recorder, l *metalNemotronFFN, rows int) error {
	d := m.decoder
	if err := firstErr(l.up.record(r, d.xn.b, d.gate.b, rows), recordBarrier(r)); err != nil {
		return err
	}
	if l.upBias != nil {
		if err := firstErr(r.AddBias(d.gate.b, l.upBias, d.gate.b, rows, l.hidden), recordBarrier(r)); err != nil {
			return err
		}
	}
	if err := firstErr(r.Unary(d.gate.b, d.gate.b, unaryReLU2), recordBarrier(r),
		l.down.recordAdd(r, d.gate.b, d.mo.b, d.dx.b, rows, d.d)); err != nil {
		return err
	}
	if l.downBias != nil {
		return firstErr(recordBarrier(r), r.AddBias(d.dx.b, l.downBias, d.dx.b, rows, d.d))
	}
	return nil
}

func (m *metalNemotronH) recordExperts(r recorder, l *metalNemotronMoE, work [4]buffer, rows int) error {
	d := m.decoder
	experts, ok := r.(nemotronExpertRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "squared-ReLU experts")
	}
	if err := l.router.record(r, d.xn.b, work[1], rows); err != nil {
		return err
	}
	in, dst := d.xn.b, d.dx.b
	if l.latentDown != nil {
		in, dst = work[2], work[3]
		zero, err := m.zero.ensure(&d.ops, rows*m.widths[2])
		if err != nil {
			return err
		}
		if err := firstErr(l.latentDown.record(r, d.xn.b, in, rows), r.Blit(zero, 0, dst, 0, rows*m.widths[2])); err != nil {
			return err
		}
	}
	if err := firstErr(recordBarrier(r), experts.MoEAddSquaredReLU(in, work[1], dst, l.bias, l.bank, rows, l.topK, l.normalize, l.scale)); err != nil {
		return err
	}
	if l.latentUp != nil {
		if err := firstErr(recordBarrier(r), l.latentUp.recordAdd(r, dst, d.mo.b, d.dx.b, rows, d.d)); err != nil {
			return err
		}
	}
	if l.shared != nil {
		return firstErr(recordBarrier(r), m.recordFFN(r, l.shared, rows))
	}
	return nil
}

func nemotronHMemoryProfile(raw *gguf.RawFileHandle, w nemotronh.Weights, layout nemotronHMetalLayout) (ModelMemory, error) {
	m := newMemoryProfile(raw, len(w.Layers))
	m.TrainedContext = w.Context
	m.StatePerStream = layout.stateBytes
	m.singleHistory = layout.snapshotBytes
	if w.Context >= nemotronBranchMin {
		m.singleHistory += layout.snapshotBytes * int64(1+nemotronPeriodicCount(w.Context))
	}
	if w.HeadDim < 1 || layout.heads > math.MaxInt32/w.HeadDim {
		return ModelMemory{}, fmt.Errorf("nlp/gpu: invalid Nemotron-H memory geometry")
	}
	attention := 1
	if layout.totalKVHeads == 0 {
		attention = 0
	}
	var err error
	m.KVPerToken, err = memoryKVByStorage(max(1, layout.totalKVHeads), w.HeadDim, attention, false)
	m.f32KV = !compactKVHead(w.HeadDim)
	// Each layer allocates keys and values separately. The Metal
	// allocator accepts a signed 32-bit byte count for each buffer.
	if layout.totalKVHeads > 0 {
		rowBytes := m.kvFormat(false).bytesFor(int64(layout.kvHeads) * int64(w.HeadDim))
		if rowBytes > math.MaxInt32 {
			return ModelMemory{}, fmt.Errorf("nlp/gpu: Nemotron-H KV row exceeds Metal buffer limit")
		}
		m.contiguousLimit = int(math.MaxInt32 / rowBytes)
	}
	if err != nil {
		return ModelMemory{}, err
	}
	row := decoderScratchBytes(w.Dim, layout.heads*w.HeadDim, layout.kvHeads*w.HeadDim,
		layout.hidden, 0, 0, layout.packed, false)
	m.FixedScratch = row + 4*int64(w.Embedding.Shape[0])
	m.ScratchPerRow = row
	for _, width := range layout.widths {
		m.ScratchPerRow += 4 * int64(width)
	}
	return m, nil
}

// copyPromptState moves only the recurrent state. Attention appends to
// existing KV, so its prefix remains valid until a shorter restart.
func (m *metalNemotronH) copyPromptState(data buffer, pos int, restore bool) error {
	if data == nil || pos <= 0 || pos > m.position || (!restore && (pos != m.position || m.failed)) {
		return fmt.Errorf("nlp/gpu: invalid Nemotron-H checkpoint at %d", pos)
	}
	r, err := m.decoder.ops.newRecorder()
	if err != nil {
		return err
	}
	defer r.Free()
	offset := 0
	move := func(b buffer, n int) error {
		start := offset
		offset += n
		if restore {
			return r.Blit(data, start, b, 0, n)
		}
		return r.Blit(b, 0, data, start, n)
	}
	for i := range m.layers {
		mix := m.layers[i].mixer
		if mix == nil {
			continue
		}
		// History buffers alternate once per chunk, independent of token parity.
		history := mix.args.History
		if m.history != 0 {
			history = mix.args.NextHistory
		}
		if err := move(mix.args.State, mix.stateFloats); err != nil {
			return err
		}
		if err := move(history, mix.historyFloats); err != nil {
			return err
		}
	}
	if err := r.Finish(); err != nil {
		if restore {
			m.failed = true
		}
		return err
	}
	if restore {
		m.position, m.failed = pos, false
	}
	return nil
}
