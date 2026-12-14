package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/lfm"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type gatedShortConvRecorder interface {
	GatedShortConvolution(projected, filter, history, next, out buffer, width, rows, taps int, reset bool) error
}

type metalLFMConv struct {
	in      linear
	filter  buffer
	history [2]buffer
}

type metalLFMAttention struct {
	gate         linear
	window       int
	keys, values [2]buffer
}

type liquidWindowRecorder interface {
	UpdateLiquidWindow(oldK, oldV, currentK, currentV, nextK, nextV buffer, offset, retained, appended int) error
}

type headGateRecorder interface {
	SigmoidHeadGate(attention, gates buffer, headWidth, count int) error
}

type metalLFM struct {
	decoder  *Decoder
	conv     []metalLFMConv
	attn     []metalLFMAttention
	localInv buffer
	state    int
	position int
	lastRows int
	failed   bool
	taps     int
	bcx      growBuffer
}

func newLFMMetal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	model, err := lfm.Load(raw)
	if err != nil {
		return nil, err
	}
	c := model.Config
	if limit < 0 || limit > c.Context {
		return nil, fmt.Errorf("nlp/gpu: Liquid context limit %d outside [0,%d]", limit, c.Context)
	}
	if limit == 0 {
		limit = min(c.Context, 8192)
	}
	if limit > math.MaxInt32/(c.KVHeads*c.HeadDim) || c.Taps > math.MaxInt32/c.Dim {
		return nil, fmt.Errorf("nlp/gpu: Liquid cache geometry exceeds Metal buffer limits")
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
	if compactKVHead(c.HeadDim) {
		storage = kvF16
	}
	if err := setMetalKVStorage(&ops, dev, storage); err != nil {
		return nil, err
	}
	cfg := nlp.LlamaConfig{Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads, Hidden: c.Hidden, Ctx: limit,
		Vocab: c.Vocab, Eps: c.Eps, RopeBase: c.RopeBase}
	d, err := newDecoderWithHeadDim(cfg, nil, ops, c.HeadDim)
	if err != nil {
		return nil, err
	}
	d.kvStorage, d.mappedEmbed, d.separateQKVOnly = storage, &model.Embedding, true
	if c.Experts > 0 {
		if err := configureMappedMetalMoE(&d.ops, dev, raw); err != nil {
			return nil, err
		}
		d.moe, d.residentMoE = true, true
		d.nExperts, d.topK = c.Experts, c.TopK
		d.moeSigmoid, d.routedScale = c.ExpertGating == 2, float32(c.ExpertScale)
	}
	m := &metalLFM{decoder: d, conv: make([]metalLFMConv, len(model.Layers)), attn: make([]metalLFMAttention, len(model.Layers)), taps: c.Taps}
	mk := d.mkBuf(&err)
	makeKV := d.mkKVBuf(mk, &err)
	upload := func(q *nn.QuantLinear) linear {
		if err != nil {
			return quantLinear{}
		}
		w, loadErr := mapWeight(q)
		if loadErr == backend.ErrQuantUnsupported {
			w, loadErr = ops.uploadQWeight(q.Weight, uint32(q.QT), q.Out, q.In)
		}
		if loadErr != nil {
			err = loadErr
			return quantLinear{}
		}
		d.qweights = append(d.qweights, w)
		return quantLinear{w: w}
	}
	bias := func(x *tensor.Tensor) buffer {
		if x == nil {
			return nil
		}
		return mk(flat1D(x)).b
	}
	d.blocks = make([]block, len(model.Layers))
	for i, layer := range model.Layers {
		b := &d.blocks[i]
		b.gAttn, b.gFFN = mk(flat1D(layer.OperatorNorm.Gamma)).b, mk(flat1D(layer.FFNNorm.Gamma)).b
		if layer.PostOperatorNorm != nil {
			b.gAttn2, b.gFFN2 = mk(flat1D(layer.PostOperatorNorm.Gamma)).b, mk(flat1D(layer.PostFFNNorm.Gamma)).b
		}
		if layer.FFN != nil {
			b.wG, b.wU, b.wD = upload(layer.FFN.Gate), upload(layer.FFN.Up), upload(layer.FFN.Down)
		} else if err == nil {
			bank, uploadErr := d.ops.uploadMoEExperts(i, nil, c.Dim, c.ExpertHidden, 0, 0)
			if uploadErr != nil {
				d.Release()
				return nil, uploadErr
			}
			d.qweights = append(d.qweights, bank)
			b.moeBank, b.moeRouter = bank, d.f32Lin(mk)(layer.ExpertRouter)
			b.moeSelectionBias = mk(layer.ExpertBias).b
		}
		if a := layer.Attention; a != nil {
			b.wq, b.wk, b.wv, b.wo = upload(a.Q), upload(a.K), upload(a.V), upload(a.Out)
			b.qN, b.kN = mk(flat1D(a.QNorm.Gamma)).b, mk(flat1D(a.KNorm.Gamma)).b
			b.qBias, b.kBias, b.vBias = bias(a.QBias), bias(a.KBias), bias(a.VBias)
			b.qNEps, b.kNEps = float32(a.QNorm.Eps), float32(a.KNorm.Eps)
			m.attn[i].window = a.Window
			if a.Window == 0 {
				b.kC, b.vC = makeKV(limit*d.kvDim), makeKV(limit*d.kvDim)
			} else {
				past := min(a.Window-1, limit-1)
				capacity := (past + min(lfmPrefillRows, limit-past)) * d.kvDim
				for slot := range m.attn[i].keys {
					m.attn[i].keys[slot] = mk(make([]float32, capacity)).b
					m.attn[i].values[slot] = mk(make([]float32, capacity)).b
				}
			}
			if a.Gate != nil {
				m.attn[i].gate = upload(a.Gate)
			}
		} else {
			conv := layer.Conv
			b.wo = upload(conv.Out)
			m.conv[i] = metalLFMConv{
				in: upload(conv.In), filter: mk(conv.Filter).b,
				history: [2]buffer{mk(make([]float32, c.Dim*(c.Taps-1))).b, mk(make([]float32, c.Dim*(c.Taps-1))).b},
			}
		}
	}
	d.gFinal = mk(flat1D(model.Norm.Gamma))
	d.out = upload(model.Output)
	if len(c.RopeFactors) > 0 {
		for i, freq := range c.RotaryFrequencies(false) {
			d.invHost[i] = float32(freq)
		}
	}
	if c.LocalRopeBase > 0 {
		inv := make([]float32, c.HeadDim/2)
		for i, freq := range c.RotaryFrequencies(true) {
			inv[i] = float32(freq)
		}
		m.localInv = mk(inv).b
	}
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	d.eager = &generation.EagerDecode{Vocab: c.Vocab, Context: limit, Step: m.step, Close: func() error {
		m.bcx.release()
		return nil
	}}
	return d, nil
}

const lfmPrefillRows = 512

func (m *metalLFM) step(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	vocab := m.decoder.v
	for start := 0; start < len(tokens); {
		end := min(start+lfmPrefillRows, len(tokens))
		chunkCacheOnly := cacheOnly || (lastOnly && end < len(tokens))
		chunkOut := out
		if chunkCacheOnly {
			chunkOut = nil
		} else if !lastOnly && out != nil {
			chunkOut = out[start*vocab : end*vocab]
		}
		if err := m.stepChunk(tokens[start:end], pos+start, lastOnly, chunkCacheOnly, chunkOut); err != nil {
			return err
		}
		start = end
	}
	return nil
}

func (m *metalLFM) stepChunk(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	d := m.decoder
	rows := len(tokens)
	if pos != 0 && (m.failed || pos != m.position) {
		return fmt.Errorf("nlp/gpu: Liquid position %d does not continue its decoder state", pos)
	}
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	bcx, err := m.bcx.ensure(d.ops.newBuffer, rows*3*d.d)
	if err != nil {
		return err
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
	conv, ok := r.(gatedShortConvRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "gated short convolution")
	}
	for i, b := range d.blocks {
		if err := firstErr(d.recordAttnNorm(r, b, rows), recordBarrier(r)); err != nil {
			return err
		}
		if short := m.conv[i]; short.in != nil {
			err = firstErr(short.in.record(r, d.xn.b, bcx, rows), recordBarrier(r),
				conv.GatedShortConvolution(bcx, short.filter, short.history[m.state], short.history[1-m.state], d.mo.b, d.d, rows, m.taps, pos == 0),
				recordBarrier(r), d.recordOutputProjection(r, b, d.mo.b, rows))
		} else {
			err = m.attention(r, b, m.attn[i], rows, pos)
		}
		if err := firstErr(err, recordBarrier(r), d.recordFFNSublayer(r, nil, b, rows), recordBarrier(r)); err != nil {
			return err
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
	m.state, m.position, m.lastRows, m.failed = 1-m.state, pos+len(tokens), len(tokens), false
	if len(out) > 0 {
		return logits.DownloadF32(out)
	}
	return nil
}

func (m *metalLFM) attention(r recorder, b block, a metalLFMAttention, rows, pos int) error {
	d := m.decoder
	inv := d.dinv.b
	if a.window > 0 && m.localInv != nil {
		inv = m.localInv
	}
	if err := firstErr(d.recordSeparateQKV(r, b, rows), recordBarrier(r),
		r.RoPEAt(d.q.b, inv, d.q.b, 0, rows, d.qDim, d.h, d.dk, d.half, pos, d.posDiv),
		r.RoPEAt(d.k.b, inv, d.k.b, 0, rows, d.kvDim, d.kvH, d.dk, d.half, pos, d.posDiv),
		recordBarrier(r)); err != nil {
		return err
	}
	var err error
	if a.window > 0 {
		err = m.localAttention(r, a, rows, pos)
	} else {
		err = m.fullAttention(r, b, rows, pos)
	}
	if err != nil {
		return err
	}
	if a.gate != nil {
		gate, ok := r.(headGateRecorder)
		if !ok {
			return missingRecorderFeature(d.ops.name, "sigmoid attention head gate")
		}
		if err := firstErr(recordBarrier(r), a.gate.record(r, d.xn.b, d.q.b, rows),
			recordBarrier(r), gate.SigmoidHeadGate(d.attn.b, d.q.b, d.dk, rows*d.h)); err != nil {
			return err
		}
	}
	return firstErr(err, recordBarrier(r), d.recordOProj(r, b, rows))
}

func (m *metalLFM) localAttention(r recorder, a metalLFMAttention, rows, pos int) error {
	d := m.decoder
	update, ok := r.(liquidWindowRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "sliding KV window")
	}
	prev := m.state
	past, offset := 0, 0
	if pos > 0 {
		past = min(pos, a.window-1)
		// The prior chunk keeps its own rows and the historical rows its
		// first query required. Only the tail survives into this chunk.
		offset = min(pos-m.lastRows, a.window-1) + m.lastRows - past
	}
	nextK, nextV := a.keys[1-prev], a.values[1-prev]
	if err := firstErr(update.UpdateLiquidWindow(a.keys[prev], a.values[prev], d.k.b, d.v_.b, nextK, nextV,
		offset*d.kvDim, past*d.kvDim, rows*d.kvDim), recordBarrier(r)); err != nil {
		return err
	}
	keys := past + rows
	window := a.window
	if keys <= window {
		window = 0
	}
	return r.MHA(d.q.b, nextK, nextV, d.attn.b, rows, keys, d.qDim, d.h, d.kvH, d.dk, 1, window, d.scale)
}

func (m *metalLFM) fullAttention(r recorder, b block, rows, pos int) error {
	d := m.decoder
	if err := firstErr(d.recordKVPairCopy2D(r, d.k.b, 0, d.kvDim, d.v_.b, 0, d.kvDim,
		b.kC, b.vC, pos*d.kvDim, d.kvDim, rows, d.kvDim), recordBarrier(r)); err != nil {
		return err
	}
	key, value, storage := b.kC, b.vC, d.kvStorage
	if pos == 0 && rows > 1 {
		key, value, storage = d.k.b, d.v_.b, kvF32
	}
	return d.recordMHAStorage(r, nil, d.q.b, key, value, d.attn.b, nil, rows, pos+rows, 0, storage)
}
