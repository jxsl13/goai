package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
)

type metalWindowAttention struct {
	gate                   linear
	inverse                buffer
	heads, kvHeads, rotary int
	window                 int
	keys, values           [2]buffer
}

type liquidWindowRecorder interface {
	UpdateLiquidWindow(oldK, oldV, currentK, currentV, nextK, nextV buffer, offset, retained, appended int) error
}

type headGateRecorder interface {
	SigmoidHeadGate(attention, gates buffer, headWidth, count int) error
}

type metalWindowDecoder struct {
	decoder      *Decoder
	conv         []metalLFMConv
	attn         []metalWindowAttention
	architecture string
	state        int
	position     int
	lastRows     int
	failed       bool
	taps         int
	bcx          growBuffer
}

const windowDecoderRows = 512

func (m *metalWindowDecoder) step(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	vocab := m.decoder.v
	for start := 0; start < len(tokens); {
		end := min(start+windowDecoderRows, len(tokens))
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

func (m *metalWindowDecoder) stepChunk(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	d := m.decoder
	rows := len(tokens)
	if pos != 0 && (m.failed || pos != m.position) {
		return fmt.Errorf("nlp/gpu: %s position %d does not continue its decoder state", m.architecture, pos)
	}
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return err
	}
	old := d.selectScratch(scratch)
	defer d.selectScratch(old)
	var bcx buffer
	if m.taps > 0 {
		bcx, err = m.bcx.ensure(d.ops.newBuffer, rows*3*d.d)
		if err != nil {
			return err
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
	for i, b := range d.blocks {
		if err := firstErr(d.recordAttnNorm(r, b, rows), recordBarrier(r)); err != nil {
			return err
		}
		if len(m.conv) > 0 && m.conv[i].in != nil {
			short := m.conv[i]
			conv, ok := r.(gatedShortConvRecorder)
			if !ok {
				return missingRecorderFeature(d.ops.name, "gated short convolution")
			}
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

func (m *metalWindowDecoder) attention(r recorder, b block, a metalWindowAttention, rows, pos int) error {
	d := m.decoder
	heads, kvHeads, qDim, kvDim := d.h, d.kvH, d.qDim, d.kvDim
	d.h, d.kvH, d.qDim, d.kvDim = a.heads, a.kvHeads, a.heads*d.dk, a.kvHeads*d.dk
	defer func() { d.h, d.kvH, d.qDim, d.kvDim = heads, kvHeads, qDim, kvDim }()
	inv := a.inverse
	if inv == nil {
		inv = d.dinv.b
	}
	if err := m.recordQKV(r, b, inv, a.rotary, rows, pos); err != nil {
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

func (m *metalWindowDecoder) recordQKV(r recorder, b block, inv buffer, rotaryDim, rows, pos int) error {
	d := m.decoder
	if b.wqkv == nil {
		return firstErr(d.recordSeparateQKV(r, b, rows), recordBarrier(r),
			r.RoPEAt(d.q.b, inv, d.q.b, 0, rows, d.qDim, d.h, d.dk, rotaryDim/2, pos, d.posDiv),
			r.RoPEAt(d.k.b, inv, d.k.b, 0, rows, d.kvDim, d.kvH, d.dk, rotaryDim/2, pos, d.posDiv),
			recordBarrier(r))
	}
	rotary, ok := r.(rotaryPairRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "packed split-half rotary")
	}
	stride := d.qDim + 2*d.kvDim
	return firstErr(d.recordQKVProjWith(r, b.wqkv, b.qkvBias, rows), recordBarrier(r),
		rotary.RotaryPair(d.qkv.b, d.qkv.b, inv, rows, stride, stride, d.h, 0, d.kvH, d.qDim,
			d.dk, rotaryDim, pos, d.posDiv, 1),
		recordBarrier(r),
		r.Copy2D(d.qkv.b, 0, stride, d.q.b, 0, d.qDim, rows, d.qDim),
		r.Copy2D(d.qkv.b, d.qDim, stride, d.k.b, 0, d.kvDim, rows, d.kvDim),
		r.Copy2D(d.qkv.b, d.qDim+d.kvDim, stride, d.v_.b, 0, d.kvDim, rows, d.kvDim),
		recordBarrier(r))
}

func metalWindowCacheTokens(window, limit int) int {
	if limit <= 0 {
		return 0
	}
	past := min(window-1, limit-1)
	return past + min(windowDecoderRows, limit-past)
}

func (a *metalWindowAttention) allocateCache(b *block, limit, width int,
	mk func([]float32) *bufSlot, makeKV func(int) buffer) {
	stride := a.kvHeads * width
	if a.window == 0 {
		b.kC, b.vC = makeKV(limit*stride), makeKV(limit*stride)
		return
	}
	capacity := metalWindowCacheTokens(a.window, limit) * stride
	for slot := range a.keys {
		a.keys[slot] = mk(make([]float32, capacity)).b
		a.values[slot] = mk(make([]float32, capacity)).b
	}
}

func (m *metalWindowDecoder) localAttention(r recorder, a metalWindowAttention, rows, pos int) error {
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
	if d.dk > maxF32AttentionHead {
		rect, ok := r.(rectangularAttentionRecorder)
		if !ok {
			return missingRecorderFeature(d.ops.name, "wide sliding-window attention")
		}
		return rect.MHARect(d.q.b, nextK, nextV, d.attn.b, rows, keys, d.h, d.kvH, d.dk, d.dk, 1, window, d.scale)
	}
	return r.MHA(d.q.b, nextK, nextV, d.attn.b, rows, keys, d.qDim, d.h, d.kvH, d.dk, 1, window, d.scale)
}

func (m *metalWindowDecoder) fullAttention(r recorder, b block, rows, pos int) error {
	d := m.decoder
	if err := firstErr(d.recordKVPairCopy2D(r, d.k.b, 0, d.kvDim, d.v_.b, 0, d.kvDim,
		b.kC, b.vC, pos*d.kvDim, d.kvDim, rows, d.kvDim), recordBarrier(r)); err != nil {
		return err
	}
	key, value, storage := b.kC, b.vC, d.kvStorage
	if pos == 0 && rows > 1 && d.dk <= maxF32AttentionHead {
		key, value, storage = d.k.b, d.v_.b, kvF32
	}
	return d.recordMHAStorage(r, nil, d.q.b, key, value, d.attn.b, nil, rows, pos+rows, 0, storage)
}

func (d *Decoder) loadMappedProjection(mapWeight func(*nn.QuantLinear) (qweight, error), errp *error) func(*nn.QuantLinear) linear {
	return func(q *nn.QuantLinear) linear {
		if *errp != nil {
			return quantLinear{}
		}
		w, loadErr := mapWeight(q)
		if loadErr == backend.ErrQuantUnsupported {
			w, loadErr = d.ops.uploadQWeight(q.Weight, uint32(q.QT), q.Out, q.In)
		}
		if loadErr != nil {
			*errp = loadErr
			return quantLinear{}
		}
		d.qweights = append(d.qweights, w)
		return quantLinear{w: w}
	}
}
