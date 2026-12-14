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

const nemotronChunkRows = 512

type metalNemotronH struct {
	decoder           *Decoder
	layers            []metalNemotronLayer
	scratch           [4]growBuffer
	zero              growBuffer
	widths            [4]int
	position, history int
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
	in, out linear
	args    gpudecode.Mamba2Buffers
	shape   gpudecode.Mamba2Geometry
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
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	source, ok := model.(interface{ NemotronHWeights() nemotronh.Weights })
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: invalid Nemotron-H weights")
	}
	w := source.NemotronHWeights()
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
	heads, kvHeads, hidden := 1, 1, 1
	packed := false
	for _, l := range w.Layers {
		if a := l.Attention; a != nil {
			heads, kvHeads = max(heads, a.Heads), max(kvHeads, a.KVHeads)
			packed = packed || a.Packed != nil
		}
		if mixer := l.Mixer; mixer != nil {
			hidden = max(hidden, mixer.Heads*mixer.HeadWidth)
		}
		if l.FFN != nil {
			hidden = max(hidden, l.FFN.Up.Out)
		}
		if l.MoE != nil && l.MoE.Shared != nil {
			hidden = max(hidden, l.MoE.Shared.Up.Out)
		}
	}
	if kvHeads > math.MaxInt32/w.HeadDim || limit > math.MaxInt32/kvHeads/w.HeadDim {
		return nil, fmt.Errorf("nlp/gpu: Nemotron-H KV cache exceeds Metal indexing limits")
	}
	cfg := nlp.LlamaConfig{Vocab: w.Embedding.Shape[0], Dim: w.Dim, Heads: heads, KVHeads: kvHeads, Layers: len(w.Layers),
		Hidden: hidden, Ctx: limit, Eps: w.Norm.Eps}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, w.HeadDim)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = storage, &w.Embedding, !packed
	m := &metalNemotronH{decoder: d, layers: make([]metalNemotronLayer, len(w.Layers))}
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
			conv := inner + 2*v.Groups*v.StateWidth
			layer.mixer = &metalNemotronMixer{
				in: upload(v.In), out: upload(v.Out),
				shape: gpudecode.Mamba2Geometry{Heads: v.Heads, HeadWidth: v.HeadWidth, Groups: v.Groups, Taps: v.Taps, Epsilon: v.Epsilon},
				args: gpudecode.Mamba2Buffers{Filter: vector(v.Filter), Bias: vector(v.Bias),
					History: zero((v.Taps - 1) * conv), NextHistory: zero((v.Taps - 1) * conv), State: zero(inner * v.StateWidth),
					Decay: vector(v.A), Skip: vector(v.Skip), DeltaBias: vector(v.DeltaBias), Gain: vector(v.Gain)},
			}
			m.widths[0] = max(m.widths[0], v.In.Out)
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
			m.widths[1] = max(m.widths[1], v.Router.Out)
			if v.LatentDown != nil {
				routed.latentDown, routed.latentUp = upload(v.LatentDown), upload(v.LatentUp)
				m.widths[2] = max(m.widths[2], v.LatentDown.Out)
				m.widths[3] = m.widths[2]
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
	d.eager = &generation.EagerDecode{Vocab: cfg.Vocab, Context: limit, Step: m.step, Close: func() error {
		for i := range m.scratch {
			m.scratch[i].release()
		}
		m.zero.release()
		return nil
	}}
	return d, nil
}

func (m *metalNemotronH) step(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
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
		if err := m.stepChunk(tokens[start:end], pos+start, lastOnly, cacheChunk, output); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func (m *metalNemotronH) stepChunk(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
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
			if work[i], err = m.scratch[i].ensure(d.ops.newBuffer, rows*width); err != nil {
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
			err = m.recordMixer(r, l.mixer, work[0], rows, pos == 0)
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

func (m *metalNemotronH) recordMixer(r recorder, l *metalNemotronMixer, packed buffer, rows int, reset bool) error {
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
	return firstErr(l.in.record(r, d.xn.b, packed, rows), recordBarrier(r),
		mixer.Mamba2Mix(args, shape), recordBarrier(r), l.out.recordAdd(r, d.gate.b, d.mo.b, d.dx.b, rows, d.d))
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
		zero, err := m.zero.ensure(d.ops.newBuffer, rows*m.widths[2])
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
