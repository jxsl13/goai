package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

// gatedDeltaRecorder records the single-token Gated DeltaNet stages used by
// Qwen3.5 recurrent layers. Heads are 128 wide.
type gatedDeltaRecorder interface {
	PrepareGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer, keyHeads, valueHeads, taps int) error
	GatedDelta128(q, k, v, decay, beta, state, out buffer, keyHeads, valueHeads int) error
	GatedDeltaOutputSiLU128(input, gate, gain, out buffer, heads int, eps float32) error
}

// qwen35Decoder holds the Qwen3.5-specific scratch shared by all layers.
type qwen35Decoder struct {
	keyHeads, valueHeads, taps int
	qg, gate                   *bufSlot // attention: query|gate projection [2·qDim], gate [qDim]
	qkv, z, betaAlpha          *bufSlot // delta net projections [convDim], [valueDim], [2·valueHeads]
	q, k, v, decay, beta, out  *bufSlot // prepared delta net inputs and the gated output
}

// deltaNetBlock is one Gated DeltaNet layer's weights and recurrent state.
type deltaNetBlock struct {
	qkv, z, betaAlpha, out linear
	filters                buffer    // [taps, convDim], oldest tap first
	timeBias, rate, norm   buffer    // [valueHeads], [valueHeads] = -exp(A_log), [128]
	history                [2]buffer // ping-pong conv windows [taps-1, convDim]
	state                  buffer    // [valueHeads, 128, 128]
}

// NewQuantQwen35MetalFromGGUF serves a Qwen3.5 dense checkpoint (llama.cpp
// architecture "qwen35") on Metal. Projections read the mapped GGUF bytes
// directly. A context limit of zero uses the model's declared context.
// Keep raw open until Decoder.Release.
func NewQuantQwen35MetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	mapper, ok := dev.(interface {
		MapDecodeWeight(*gguf.RawFileHandle, string) (gpudecode.Weight, error)
	})
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal driver has no mapped weight support")
	}
	model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		return nil, err
	}
	ctx, err := metaContext(raw.Metadata, "qwen35", contextLimit)
	if err != nil {
		return nil, err
	}
	names := make(map[*byte]string, len(raw.Tensors))
	for name, t := range raw.Tensors {
		if len(t.Shape) == 2 && len(t.Data) > 0 {
			names[&t.Data[0]] = name
		}
	}
	pooled := dev.NewDecodeRecorderPool()
	acquire := func(concurrent bool) (recorder, error) { return uncachedMetalRecorder(pooled(concurrent)) }
	ops := metalOpsWithPool(dev, acquire)
	ops.newProfilingRecorder = func(maxEvents int, dst *backend.RecorderProfile) (recorder, error) {
		return uncachedMetalRecorder(dev.NewDecodeProfilingRecorder(maxEvents, dst))
	}
	ops.mapQWeight = func(w *nn.QuantLinear) (qweight, error) {
		if len(w.Weight) > 0 {
			if name, ok := names[&w.Weight[0]]; ok {
				return mapper.MapDecodeWeight(raw, name)
			}
		}
		return nil, backend.ErrQuantUnsupported
	}
	ops.kvStorage = kvF16
	ops.newKVBuffer = dev.NewDecodeF16KVBuffer
	d, err := newQwen35Decoder(model, ctx, ops)
	if err != nil {
		return nil, err
	}
	d.ops.mapQWeight = nil
	d.mappedEmbed = &model.TokEmb
	return d, nil
}

// metaContext resolves a context limit against the GGUF's declared context.
func metaContext(meta map[string]any, arch string, limit int) (int, error) {
	declared := 0
	switch v := meta[arch+".context_length"].(type) {
	case uint32:
		declared = int(v)
	case uint64:
		declared = int(min(v, math.MaxInt32))
	}
	if declared <= 0 {
		return 0, fmt.Errorf("nlp/gpu: %s GGUF has no context_length", arch)
	}
	if limit < 0 || limit > declared {
		return 0, fmt.Errorf("nlp/gpu: %s cache limit %d outside [0,%d]", arch, limit, declared)
	}
	if limit == 0 {
		return declared, nil
	}
	return limit, nil
}

func newQwen35Decoder(m *nlp.QuantQwen35, ctx int, ops backendOps) (*Decoder, error) {
	c := m.Config
	if c.StateDim != 128 {
		return nil, fmt.Errorf("nlp/gpu(%s): qwen35 needs 128-wide delta heads, got %d", ops.name, c.StateDim)
	}
	if !compactKVHead(c.HeadDim) {
		return nil, fmt.Errorf("nlp/gpu(%s): qwen35 head width %d has no binary16 attention", ops.name, c.HeadDim)
	}
	if ops.uploadQWeight == nil {
		return nil, fmt.Errorf("nlp/gpu(%s): backend has no resident quantized upload", ops.name)
	}
	lc := nlp.LlamaConfig{
		Vocab: c.Vocab, Ctx: ctx, Dim: c.Dim, Heads: c.Heads, KVHeads: c.KVHeads,
		Layers: c.Layers, Hidden: c.Hidden, Eps: float64(c.Eps), RopeBase: c.RopeBase,
	}
	d, err := newDecoderWithHeadDim(lc, nil, ops, c.HeadDim)
	if err != nil {
		return nil, err
	}
	// Partial NeoX rotary: the first RopeDim channels of each head rotate,
	// channel i paired with i+RopeDim/2.
	d.rotaryDim, d.half = c.RopeDim, c.RopeDim/2
	d.invHost = make([]float32, d.half)
	for i := range d.invHost {
		d.invHost[i] = float32(math.Pow(c.RopeBase, -2*float64(i)/float64(c.RopeDim)))
	}
	d.posDiv = 1
	d.kvStorage = ops.kvStorage
	d.separateQKVOnly = true

	mk := d.mkBuf(&err)
	mkCache := d.mkKVBuf(mk, &err)
	qlin := func(w *nn.QuantLinear) linear {
		if err != nil {
			return quantLinear{}
		}
		var q qweight
		var e error
		if ops.mapQWeight != nil {
			q, e = ops.mapQWeight(w)
		}
		if q == nil && (e == nil || e == backend.ErrQuantUnsupported) {
			q, e = ops.uploadQWeight(w.Weight, uint32(w.QT), w.Out, w.In)
		}
		if e != nil {
			err = e
			return quantLinear{}
		}
		d.qweights = append(d.qweights, q)
		return quantLinear{w: q}
	}
	// concat uploads two projections that share an input as one weight whose
	// output row is [a | b]; GGUF rows are contiguous, so this appends bytes.
	concat := func(a, b *nn.QuantLinear) linear {
		if err != nil {
			return quantLinear{}
		}
		if a.QT != b.QT || a.In != b.In {
			err = fmt.Errorf("nlp/gpu(%s): qwen35 beta/alpha projections differ in format", ops.name)
			return quantLinear{}
		}
		bytes := append(append(make([]byte, 0, len(a.Weight)+len(b.Weight)), a.Weight...), b.Weight...)
		q, e := ops.uploadQWeight(bytes, uint32(a.QT), a.Out+b.Out, a.In)
		if e != nil {
			err = e
			return quantLinear{}
		}
		d.qweights = append(d.qweights, q)
		return quantLinear{w: q}
	}

	convDim, valueDim := 2*c.KeyHeads*c.StateDim+c.ValueHeads*c.StateDim, c.ValueHeads*c.StateDim
	for l, layer := range m.Layers {
		gb := block{gAttn: mk(layer.AttnNorm).b, gFFN: mk(layer.PostNorm).b}
		gb.wG, gb.wU, gb.wD = qlin(layer.FFN.Gate), qlin(layer.FFN.Up), qlin(layer.FFN.Down)
		if a := layer.Attn; a != nil {
			gb.wq, gb.wk, gb.wv, gb.wo = qlin(a.Wq), qlin(a.Wk), qlin(a.Wv), qlin(a.Wo)
			gb.qN, gb.kN, gb.qNEps, gb.kNEps = mk(a.QNorm).b, mk(a.KNorm).b, c.Eps, c.Eps
			gb.kC, gb.vC = mkCache(d.maxLen*d.kvDim), mkCache(d.maxLen*d.kvDim)
		} else {
			dn := layer.DeltaNet
			filters := make([]float32, len(dn.Conv))
			for ch := range convDim {
				for t := range c.ConvKernel {
					filters[t*convDim+ch] = dn.Conv[ch*c.ConvKernel+t]
				}
			}
			gb.dnet = &deltaNetBlock{
				qkv: qlin(dn.QKV), z: qlin(dn.Gate), betaAlpha: concat(dn.Beta, dn.Alpha), out: qlin(dn.Out),
				filters: mk(filters).b, timeBias: mk(dn.DtBias).b, rate: mk(dn.A).b, norm: mk(dn.Norm).b,
				state: mk(make([]float32, c.ValueHeads*c.StateDim*c.StateDim)).b,
			}
			for i := range gb.dnet.history {
				gb.dnet.history[i] = mk(make([]float32, (c.ConvKernel-1)*convDim)).b
			}
		}
		if err != nil {
			d.Release()
			return nil, fmt.Errorf("nlp/gpu(%s): qwen35 layer %d: %w", ops.name, l, err)
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(m.Norm)
	d.out = qlin(m.Out)
	d.allocScratch(mk)
	d.qwen35 = &qwen35Decoder{
		keyHeads: c.KeyHeads, valueHeads: c.ValueHeads, taps: c.ConvKernel,
		qg: mk(make([]float32, 2*d.qDim)), gate: mk(make([]float32, d.qDim)),
		qkv: mk(make([]float32, convDim)), z: mk(make([]float32, valueDim)), betaAlpha: mk(make([]float32, 2*c.ValueHeads)),
		q: mk(make([]float32, c.KeyHeads*c.StateDim)), k: mk(make([]float32, c.KeyHeads*c.StateDim)),
		v: mk(make([]float32, valueDim)), decay: mk(make([]float32, c.ValueHeads)), beta: mk(make([]float32, c.ValueHeads)),
		out: mk(make([]float32, valueDim)),
	}
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// resetQwen35State zeroes every recurrent layer's conv windows and state.
func (d *Decoder) resetQwen35State() error {
	s := d.qwen35
	window := make([]float32, (s.taps-1)*(2*s.keyHeads+s.valueHeads)*128)
	state := make([]float32, s.valueHeads*128*128)
	for _, b := range d.blocks {
		if b.dnet == nil {
			continue
		}
		if err := firstErr(b.dnet.history[0].UploadF32(window), b.dnet.history[1].UploadF32(window), b.dnet.state.UploadF32(state)); err != nil {
			return err
		}
	}
	return nil
}

// recordQwen35Block records one layer for the token at pos:
// dx += mixer(norm(dx)); dx += ffn(norm(dx)).
func (d *Decoder) recordQwen35Block(r recorder, features *modelRecorders, b block, pos int) error {
	var e error
	if b.dnet != nil {
		e = d.recordQwen35DeltaNet(r, features.gatedDelta, b, pos)
	} else {
		e = d.recordQwen35Attention(r, features, b, pos)
	}
	return firstErr(e, recordBarrier(r), d.recordFFNSublayer(r, nil, b, 1), recordBarrier(r))
}

func (d *Decoder) recordQwen35DeltaNet(r recorder, gd gatedDeltaRecorder, b block, pos int) error {
	s, n := d.qwen35, b.dnet
	convDim := (2*s.keyHeads + s.valueHeads) * 128
	window := (s.taps - 1) * convDim
	read, write := n.history[pos%2], n.history[(pos+1)%2]
	return firstErr(
		d.recordAttnNorm(r, b, 1),
		recordBarrier(r),
		n.qkv.record(r, d.xn.b, s.qkv.b, 1),
		n.z.record(r, d.xn.b, s.z.b, 1),
		n.betaAlpha.record(r, d.xn.b, s.betaAlpha.b, 1),
		recordBarrier(r),
		gd.PrepareGatedDelta128(s.qkv.b, s.betaAlpha.b, n.filters, read, n.timeBias, n.rate,
			s.q.b, s.k.b, s.v.b, s.decay.b, s.beta.b, s.keyHeads, s.valueHeads, s.taps),
		// Slide the conv window into the other buffer: [read[1:], qkv].
		r.Blit(read, convDim, write, 0, window-convDim),
		r.Blit(s.qkv.b, 0, write, window-convDim, convDim),
		recordBarrier(r),
		gd.GatedDelta128(s.q.b, s.k.b, s.v.b, s.decay.b, s.beta.b, n.state, s.out.b, s.keyHeads, s.valueHeads),
		recordBarrier(r),
		gd.GatedDeltaOutputSiLU128(s.out.b, s.z.b, n.norm, s.out.b, s.valueHeads, d.eps),
		recordBarrier(r),
		n.out.recordAdd(r, s.out.b, d.mo.b, d.dx.b, 1, d.d),
	)
}

func (d *Decoder) recordQwen35Attention(r recorder, features *modelRecorders, b block, pos int) error {
	s, hd := d.qwen35, d.dk
	e := firstErr(
		d.recordAttnNorm(r, b, 1),
		recordBarrier(r),
		b.wq.record(r, d.xn.b, s.qg.b, 1),
		b.wk.record(r, d.xn.b, d.k.b, 1),
		b.wv.record(r, d.xn.b, d.v_.b, 1),
		recordBarrier(r),
		// Each head's projection row is [query | gate].
		r.Copy2D(s.qg.b, 0, 2*hd, d.q.b, 0, hd, d.h, hd),
		r.Copy2D(s.qg.b, hd, 2*hd, s.gate.b, 0, hd, d.h, hd),
		recordBarrier(r),
	)
	if e != nil {
		return e
	}
	if used, err := d.recordQKHeads(r, b, d.q.b, d.k.b, 1, d.qDim, d.kvDim, 0); err != nil {
		return err
	} else if !used {
		return fmt.Errorf("nlp/gpu(%s): recorder lacks per-head query/key normalization", d.ops.name)
	}
	return firstErr(
		d.recordSeparateRotary(r, b, 1, pos),
		d.recordKVPairBlit(r, d.k.b, 0, d.v_.b, 0, b.kC, b.vC, pos*d.kvDim, d.kvDim),
		r.Unary(s.gate.b, s.gate.b, unarySigmoid),
		recordBarrier(r),
		d.recordMHA(r, features, d.q.b, b.kC, b.vC, d.attn.b, 1, pos+1),
		recordBarrier(r),
		d.binElem(r, d.attn.b, s.gate.b, d.attn.b, binaryMul, 1, d.qDim),
		recordBarrier(r),
		d.recordOProj(r, b, 1),
	)
}
