package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/lfm2"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type gatedShortConvRecorder interface {
	GatedShortConvolution(projected, filter, history, next, out buffer, width, rows, taps int, reset bool) error
}

type metalLFM2Conv struct {
	in, out linear
	filter  buffer
	history [2]buffer
}

type metalLFM2 struct {
	decoder  *Decoder
	conv     []metalLFM2Conv
	state    int
	position int
	failed   bool
	taps     int
	window   int
	bcx      growBuffer
}

func newLFM2Metal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	model, err := lfm2.Load(raw)
	if err != nil {
		return nil, err
	}
	c := model.Config
	if limit < 0 || limit > c.Context {
		return nil, fmt.Errorf("nlp/gpu: LFM2 context limit %d outside [0,%d]", limit, c.Context)
	}
	if limit == 0 {
		limit = min(c.Context, 8192)
	}
	if limit > math.MaxInt32/(c.KVHeads*c.HeadDim) || c.Taps > math.MaxInt32/c.Dim {
		return nil, fmt.Errorf("nlp/gpu: LFM2 cache geometry exceeds Metal buffer limits")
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
	m := &metalLFM2{decoder: d, conv: make([]metalLFM2Conv, len(model.Layers)), taps: c.Taps, window: c.Window}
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
		b.wG, b.wU, b.wD = upload(layer.FFN.Gate), upload(layer.FFN.Up), upload(layer.FFN.Down)
		if a := layer.Attention; a != nil {
			b.wq, b.wk, b.wv, b.wo = upload(a.Q), upload(a.K), upload(a.V), upload(a.Out)
			b.qN, b.kN = mk(flat1D(a.QNorm.Gamma)).b, mk(flat1D(a.KNorm.Gamma)).b
			b.qBias, b.kBias, b.vBias = bias(a.QBias), bias(a.KBias), bias(a.VBias)
			b.qNEps, b.kNEps = float32(a.QNorm.Eps), float32(a.KNorm.Eps)
			b.kC, b.vC = makeKV(limit*d.kvDim), makeKV(limit*d.kvDim)
		} else {
			conv := layer.Conv
			m.conv[i] = metalLFM2Conv{
				in: upload(conv.In), out: upload(conv.Out), filter: mk(conv.Filter).b,
				history: [2]buffer{mk(make([]float32, c.Dim*(c.Taps-1))).b, mk(make([]float32, c.Dim*(c.Taps-1))).b},
			}
		}
	}
	d.gFinal = mk(flat1D(model.Norm.Gamma))
	d.out = upload(model.Output)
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

const lfm2PrefillRows = 512

func (m *metalLFM2) step(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	vocab := m.decoder.v
	for start := 0; start < len(tokens); {
		end := min(start+lfm2PrefillRows, len(tokens))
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

func (m *metalLFM2) stepChunk(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	d := m.decoder
	rows := len(tokens)
	if pos != 0 && (m.failed || pos != m.position) {
		return fmt.Errorf("nlp/gpu: LFM2 position %d does not continue its decoder state", pos)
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
				conv.GatedShortConvolution(bcx, short.filter, short.history[m.state], short.history[1-m.state], d.ao.b, d.d, rows, m.taps, pos == 0),
				recordBarrier(r), short.out.recordAdd(r, d.ao.b, d.mo.b, d.dx.b, rows, d.d))
		} else {
			err = m.attention(r, b, rows, pos)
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
	m.state, m.position, m.failed = 1-m.state, pos+len(tokens), false
	if len(out) > 0 {
		return logits.DownloadF32(out)
	}
	return nil
}

func (m *metalLFM2) attention(r recorder, b block, rows, pos int) error {
	d := m.decoder
	if err := firstErr(d.recordSeparateQKV(r, b, rows), recordBarrier(r),
		d.recordSeparateRotary(r, b, 0, rows, pos),
		d.recordKVPairCopy2D(r, d.k.b, 0, d.kvDim, d.v_.b, 0, d.kvDim,
			b.kC, b.vC, pos*d.kvDim, d.kvDim, rows, d.kvDim), recordBarrier(r)); err != nil {
		return err
	}
	var err error
	switch {
	case pos == 0 && rows > 1:
		err = r.MHA(d.q.b, d.k.b, d.v_.b, d.attn.b, rows, rows, d.qDim, d.h, d.kvH, d.dk, 1, m.window, d.scale)
	case d.kvStorage == kvF16:
		f16, ok := r.(f16KVRecorder)
		if !ok {
			return missingRecorderFeature(d.ops.name, "binary16 attention")
		}
		err = f16.MHAF16KV(d.q.b, b.kC, b.vC, d.attn.b, rows, pos+rows, d.qDim, d.h, d.kvH, d.dk, 1, m.window, d.scale)
	default:
		err = r.MHA(d.q.b, b.kC, b.vC, d.attn.b, rows, pos+rows, d.qDim, d.h, d.kvH, d.dk, 1, m.window, d.scale)
	}
	return firstErr(err, recordBarrier(r), d.recordOProj(r, b, rows))
}
