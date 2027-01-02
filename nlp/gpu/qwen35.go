package gpu

import (
	"fmt"
	"math"
	"strings"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

// gatedDeltaRecorder records the Gated DeltaNet stages used by Qwen3.5
// recurrent layers over consecutive tokens. Heads are 128 wide.
type gatedDeltaRecorder interface {
	PrepareGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta buffer, tokens, keyHeads, valueHeads, taps, qkvStride int) error
	GatedDelta128(q, k, v, decay, beta, state, out buffer, tokens, keyHeads, valueHeads int) error
	GatedDeltaOutputSiLU128(input, gate, gain, out buffer, tokens, heads, gateStride, gateOffset int, eps float32) error
}

type gatedDeltaPairRecorder interface {
	GatedDeltaPair128(q, k, v, decay, beta, parent, first, next, out buffer, keyHeads, valueHeads int) error
}

const qwen35ScratchCount = 10

// qwen35Scratch holds the Qwen3.5-specific activations of a batch of rows.
type qwen35Scratch struct {
	qg                        buffer // interleaved query and gate per attention head
	qkv, z, betaAlpha         buffer // delta net projections; packed QKV may include z
	q, k, v, decay, beta, out buffer // prepared delta net inputs and the gated output
	visionAngles              buffer
	rotaryShift               int
}

// qwen35Decoder holds the Qwen3.5-specific scratch shared by all layers: a
// resident single-row set for decode and a set that grows with the largest
// prompt chunk.
type qwen35Decoder struct {
	groupedExpertPrefill       bool
	mlx4Experts                bool
	nextPos                    int
	prefillRows                int
	visionSections             [4]int
	keyHeads, valueHeads, taps int
	widths                     [qwen35ScratchCount]int // per-row element counts, in qwen35Scratch field order
	step                       qwen35Scratch
	wide                       [qwen35ScratchCount]growBuffer
	checkpoints                map[*Qwen35Checkpoint]struct{}
	prefix                     *qwen35PrefixCache
	loadMTP                    func() (*qwen35MetalMTP, error)
	mtp                        *qwen35MetalMTP
	qwen4                      *qwen4Decoder // nil for Qwen3.5
}

// Qwen35MetalOption configures a Qwen3.5 Metal decoder at construction.
type Qwen35MetalOption func(*qwen35MetalConfig)

type qwen35MetalConfig struct {
	prefillRows int
	kvStorage   kvStorage
	prefixSlots int
	pool        metalBatchConfig
}

// WithQwen35PrefixCache enables reuse of matching prompt chunks in this
// decoder's live KV cache. Generate, StepNLast and StepNLastInto can reuse
// the prefix when starting at position zero. An external speculative draft
// can reuse its KV-only prefill. Each slot holds a recurrent checkpoint
// with its active convolution windows. A checkpoint at the end of a prompt
// also retains that prompt's final logits. With two or more slots, requests
// that fork can retain their last compatible shared chunk. After an
// extension, the cache favors a full-width chunk for future growth.
// A single-slot cache may then replay the suffix on an exact repeat.
// With embedded MTP generation the checkpoint also keeps the preceding
// target residual for the draft. Ordinary and MTP prompts reuse checkpoints
// from their own prefill path. Use zero slots to disable the cache.
func WithQwen35PrefixCache(slots int) Qwen35MetalOption {
	return func(c *qwen35MetalConfig) { c.prefixSlots = slots }
}

// WithQwen35Q8KV stores keys and values as signed bytes with one binary16
// scale per 32 values. It reduces the cache size to 53.125% of the default
// binary16 cache. Quantization can change logits and generated text.
func WithQwen35Q8KV() Qwen35MetalOption {
	return func(c *qwen35MetalConfig) { c.kvStorage = kvQ8 }
}

// WithQwen35PrefillChunkSize sets the maximum tokens per prefill batch.
// The default is 1024 rows. A larger value trades scratch memory for fewer
// batches on long prompts.
func WithQwen35PrefillChunkSize(rows int) Qwen35MetalOption {
	return func(c *qwen35MetalConfig) { c.prefillRows = rows }
}

func (s *qwen35Decoder) prefillChunkRows(remaining int) int {
	rows := min(s.prefillRows, remaining)
	// Preserve the established prompt chunk boundaries used by the prefix cache.
	if tail := remaining - rows; rows > 1 && tail > 0 && tail%2 == 0 && tail < s.taps-1 {
		rows--
	}
	return rows
}

func (s *qwen35Decoder) beginStep(pos int) error {
	if pos != 0 && pos != s.nextPos {
		if s.nextPos < 0 {
			return fmt.Errorf("nlp/gpu: qwen35 recurrent state requires a restart at position 0")
		}
		return fmt.Errorf("nlp/gpu: qwen35 recurrent step at position %d needs position %d or a restart at 0", pos, s.nextPos)
	}
	if pos == 0 {
		s.discardCheckpointsAfter(0)
	}
	if s.prefix != nil {
		s.prefix.liveScores = nil
	}
	// A failed GPU operation may have applied only part of the update.
	s.nextPos = -1
	return nil
}

func (s *qwen35Scratch) fields() [qwen35ScratchCount]*buffer {
	return [qwen35ScratchCount]*buffer{&s.qg, &s.qkv, &s.z, &s.betaAlpha, &s.q, &s.k, &s.v, &s.decay, &s.beta, &s.out}
}

// scratch returns activation buffers for rows tokens.
func (s *qwen35Decoder) scratch(ops *backendOps, rows int) (qwen35Scratch, error) {
	if rows == 1 {
		return s.step, nil
	}
	var out qwen35Scratch
	for i, f := range out.fields() {
		if s.widths[i] == 0 {
			continue
		}
		b, err := s.wide[i].ensure(ops, rows*s.widths[i])
		if err != nil {
			return qwen35Scratch{}, err
		}
		*f = b
	}
	return out, nil
}

func (s *qwen35Decoder) release() {
	s.discardCheckpointsAfter(0)
	s.prefix = nil
	if s.mtp != nil {
		s.mtp.release()
		s.mtp = nil
	}
	s.loadMTP = nil
	if s.qwen4 != nil {
		s.qwen4.release()
		s.qwen4 = nil
	}
	s.nextPos = -1
	for i := range s.wide {
		s.wide[i].release()
	}
}

// deltaNetBlock is one Gated DeltaNet layer's weights and recurrent state.
type deltaNetBlock struct {
	qkv, z, betaAlpha, out linear    // qkv includes the gate when z is nil
	filters                buffer    // [taps, convDim], oldest tap first
	timeBias, rate, norm   buffer    // [valueHeads], [valueHeads] = -exp(A_log), [128]
	history                [2]buffer // ping-pong conv windows [taps-1, convDim]
	state                  buffer    // [valueHeads, 128, 128]
	pair                   [2]buffer // state after each of two verifier rows
}

// NewQuantQwen35MetalFromGGUF serves dense and routed Qwen3.5-family
// checkpoints ("qwen35" and "qwen35moe") on Metal. Projections read the mapped GGUF bytes
// directly. A context limit of zero selects up to 8192 tokens, capped by the
// checkpoint and the estimated remaining Metal budget. Pass a positive limit
// to request a specific capacity. Each context token reserves four bytes per
// KV head channel per full-attention layer (binary16 keys and values).
// Use [WithQwen35PrefillChunkSize] to tune the prefill scratch limit.
// Use [WithQwen35Q8KV] to opt into an eight-bit cache.
// Use [WithQwen35PrefixCache] to enable prompt prefix reuse.
// Keep raw open until Decoder.Release.
func NewQuantQwen35MetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int, opts ...Qwen35MetalOption) (*Decoder, error) {
	cfg := qwen35MetalConfig{prefillRows: 1024, kvStorage: kvF16}
	for _, opt := range opts {
		opt(&cfg)
	}
	if cfg.prefillRows < 1 {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 prefill chunk size must be positive, got %d", cfg.prefillRows)
	}
	if cfg.prefixSlots < 0 {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 prefix cache size must be nonnegative, got %d", cfg.prefixSlots)
	}
	return newQuantQwen35MetalFromGGUF(raw, contextLimit, 1, cfg)
}

// NewQuantQwen35Metal prepares a single-stream Metal decoder for a dense
// Qwen3.5 model that does not come from a GGUF file, such as one loaded with
// [nlp.QuantQwen35FromMLX]. contextLimit must be positive: without a file
// there is no memory profile to fit the context to the Metal budget. The
// decoder uploads its own copy of every weight, so model may be released
// once this returns.
func NewQuantQwen35Metal(model *nlp.QuantQwen35, contextLimit int) (*Decoder, error) {
	if model == nil {
		return nil, fmt.Errorf("nlp/gpu: nil Qwen3.5 model")
	}
	if contextLimit < 1 {
		return nil, fmt.Errorf("nlp/gpu: Qwen3.5 context limit must be positive, got %d", contextLimit)
	}
	for _, layer := range model.Layers {
		if layer.MoE != nil {
			return nil, fmt.Errorf("nlp/gpu: NewQuantQwen35Metal supports dense Qwen3.5 models only")
		}
	}
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	pooled := dev.NewDecodeRecorderPool()
	ops := metalOpsWithPool(dev, pooled)
	ops.newDecodeRecorder = func() (recorder, error) { return pooled(true) }
	if err := setMetalKVStorage(&ops, dev, kvF16); err != nil {
		return nil, err
	}
	var layout metalKVLayout
	layout.useStorage(&ops, dev)
	ops.kvSlabTokens = layout.seed * metalKVPageTokens
	d, err := newQwen35Decoder(model, contextLimit, 1, ops, nil)
	if err != nil {
		return nil, err
	}
	d.metalKVLayout = layout
	d.qwen35.prefillRows = 1024
	return d, nil
}

func newQuantQwen35MetalFromGGUF(raw *gguf.RawFileHandle, contextLimit, slots int, cfg qwen35MetalConfig) (d *Decoder, err error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp/gpu: nil Qwen3.5 GGUF")
	}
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
	model, streams, err := loadHybrid(raw)
	if err != nil {
		return nil, err
	}
	if streams != nil {
		defer func() {
			if d == nil {
				_ = streams.Close()
			}
		}()
		if err := cfg.pool.validateQwen4(); err != nil {
			return nil, err
		}
		if !cfg.pool.usesPagedKV() {
			return nil, fmt.Errorf("nlp/gpu: Qwen4 needs a paged KV pool")
		}
		cfg.pool.blockIndexDim = streams.Config.IndexDim
	}
	var layout metalKVLayout
	if cfg.pool.usesPagedKV() {
		paged, ok := dev.(interface{ PagedF16KVAvailable() bool })
		if !ok || !paged.PagedF16KVAvailable() || cfg.kvStorage != kvF16 {
			return nil, fmt.Errorf("nlp/gpu: paged Qwen KV requires Metal tier-2 binary16 buffers")
		}
		attention := 0
		for _, layer := range model.Layers {
			if layer.Attn != nil {
				attention++
			}
		}
		layout, err = cfg.pool.poolLayout(model.Config.KVHeads, model.Config.HeadDim, attention)
		if err != nil {
			return nil, err
		}
	}
	var memory ModelMemory
	if streams != nil {
		memory, err = qwen4MemoryProfile(raw, streams)
	} else {
		memory, err = hybridMemoryProfile(raw, model)
	}
	if err != nil {
		return nil, err
	}
	if err := memory.placeCPUExperts(raw, cfg.pool.cpuExperts); err != nil {
		return nil, err
	}
	if cfg.pool.expertSlots != 0 {
		if memory, err = memory.StreamExperts(cfg.pool.expertSlots); err != nil {
			return nil, err
		}
	}
	budget, known := decoderMemoryBudget(dev)
	budget = memory.UnifiedBudget(math.MaxInt64, budget)
	ctx, err := memory.fitContext(contextLimit, qwen35DefaultContext, slots, cfg.kvStorage, budget, known, layout.reserved)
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
	configure, err := cfg.pool.recorderSetup(dev, slots)
	if err != nil {
		return nil, err
	}
	acquire := func(concurrent bool) (recorder, error) { return configure(pooled(concurrent)) }
	ops := metalOpsWithPool(dev, acquire)
	// Single-token decode can overlap sibling projections within the existing
	// barriers. Prefill keeps the serial recorder for its GEMM scratch buffers.
	if slots == 1 || cfg.pool.usesPagedKV() {
		ops.newDecodeRecorder = func() (recorder, error) { return acquire(true) }
	}
	ops.newProfilingRecorder = func(maxEvents int, dst *backend.RecorderProfile) (recorder, error) {
		return configure(dev.NewDecodeProfilingRecorder(maxEvents, dst))
	}
	ops.mapQWeight = func(w *nn.QuantLinear) (qweight, error) {
		if len(w.Weight) > 0 {
			if name, ok := names[&w.Weight[0]]; ok {
				return mapper.MapDecodeWeight(raw, name)
			}
		}
		return nil, backend.ErrQuantUnsupported
	}
	if model.Layers[0].MoE != nil {
		if err := configureMappedMetalMoE(&ops, dev, raw); err != nil {
			return nil, err
		}
	}
	if err := setMetalKVStorage(&ops, dev, cfg.kvStorage); err != nil {
		return nil, err
	}
	layout.useStorage(&ops, dev)
	ops.kvSlabTokens = layout.seed * metalKVPageTokens
	var experts gpudecode.ExpertStream
	if cfg.pool.expertSlots != 0 {
		if experts, err = ops.streamExperts(dev, raw, cfg.pool.expertSlots); err != nil {
			return nil, err
		}
	}
	d, err = newQwen35Decoder(model, ctx, slots, ops, cfg.pool.cpuExperts)
	if err == nil && streams != nil {
		if err = d.attachQwen4(streams, slots, ops); err != nil {
			d.Release()
		}
	}
	if err != nil {
		d = nil
		if experts != nil {
			_ = experts.Close()
		}
		return nil, err
	}
	d.expertStream = experts
	arch, _ := raw.Metadata["general.architecture"].(string)
	d.qwen35.visionSections = qwenVisionSections(raw.Metadata[arch+".rope.dimension_sections"], d.half)
	if supported, ok := dev.(interface{ SupportsF32Q8Prefill() bool }); ok && !d.waitsForHost() &&
		d.kvStorage == kvF16 && len(d.blocks) == 40 && d.d == 2048 && d.hidden == 512 && d.topK == 8 && d.nExperts == 256 {
		d.qwen35.groupedExpertPrefill = qwen35Q8BlockMatrices(raw) && supported.SupportsF32Q8Prefill()
		d.qwen35.mlx4Experts = qwen35MLX4Experts(raw, len(d.blocks))
		if d.qwen35.mlx4Experts {
			d.packQwenRouters(model)
		}
	}

	if draft, draftErr := model.MTP(); draft != nil || draftErr != nil {
		draftOps := ops
		if upload := ops.uploadMoEExperts; upload != nil {
			first := model.Config.Layers
			draftOps.uploadMoEExperts = func(layer int, experts []gpudecode.MoEExpert, width, hidden int, gate, down uint32) (qweight, error) {
				return upload(first+layer, experts, width, hidden, gate, down)
			}
		}
		d.qwen35.loadMTP = func() (*qwen35MetalMTP, error) {
			if draftErr != nil {
				return nil, draftErr
			}
			mtp, err := newQwen35MetalMTP(draft, ctx, slots, draftOps)
			if err != nil {
				return nil, err
			}
			if draft.Decoder.Out == model.Out {
				mtp.draft.headScreen = d.headScreen
			}
			return mtp, nil
		}
	}

	d.metalKVLayout = layout
	d.ops.mapQWeight = nil
	d.qwen35.prefillRows = cfg.prefillRows
	if cfg.prefixSlots > 0 {
		d.qwen35.prefix = &qwen35PrefixCache{capacity: cfg.prefixSlots}
	}
	return d, nil
}

const qwen35DefaultContext = 8192

func newQwen35Decoder(m *nlp.QuantQwen35, ctx, slots int, ops backendOps, cpuExperts map[int]bool) (*Decoder, error) {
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
	if ctx > math.MaxInt32 || ops.kvSlabTokens == 0 && ctx > math.MaxInt32/slots/c.KVHeads/c.HeadDim || c.ValueHeads > math.MaxInt32/slots/c.StateDim/c.StateDim {
		return nil, fmt.Errorf("nlp/gpu(%s): Qwen3.5 batch state exceeds buffer indexing", ops.name)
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
	if len(cpuExperts) > 0 {
		cpu, ok := backend.Get(backend.CPU)
		if !ok {
			d.Release()
			return nil, fmt.Errorf("nlp/gpu: CPU backend required for host experts")
		}
		d.hostExperts = &hostExperts{ctx: backend.NewContext().WithBackend(cpu)}
		d.ops.asyncEncode = false
	}

	mk := d.mkBuf(&err)
	mkCache, mkValues := d.mkKVBuf(mk, &err), d.mkKVValueBuf(mk, &err)
	kvTokens := ops.kvSlabTokens
	if kvTokens == 0 {
		kvTokens = d.maxLen * slots
	}
	zero := func(n int) buffer {
		if ops.newZeroBuffer == nil {
			return mk(make([]float32, n)).b
		}
		if err != nil {
			return nil
		}
		out, e := ops.newZeroBuffer(n)
		if e != nil {
			err = e
			return nil
		}
		d.all = append(d.all, out)
		return out
	}
	qlin := d.quantLinears(ops, &err)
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

	convDim := (2*c.KeyHeads + c.ValueHeads) * c.StateDim
	for l, layer := range m.Layers {
		var gb block
		if len(layer.AttnNorm) > 0 { // Qwen4 normalizes its streams instead
			gb.gAttn, gb.gFFN = mk(layer.AttnNorm).b, mk(layer.PostNorm).b
		}
		if layer.MoE != nil {
			if err == nil {
				if cpuExperts[l] {
					routed := *layer.MoE
					routed.Shared, routed.SharedGate = nil, nil
					gb.hostMoE = &routed
					d.qweights = append(d.qweights, gb.hostMoE)
					d.moe = true
					d.nExperts, d.topK, d.hidden = len(routed.Experts), routed.TopK, routed.Experts[0].Gate.Out
				} else {
					err = d.uploadResidentMoE(mk, l, &gb, layer.MoE)
				}
			}
			if err == nil {
				d.uploadSharedExpert(mk, qlin, &gb, layer.MoE)
			}
		} else {
			gb.wG, gb.wU, gb.wD = qlin(layer.FFN.Gate), qlin(layer.FFN.Up), qlin(layer.FFN.Down)
		}
		if a := layer.Attn; a != nil {
			gb.wq, gb.wk, gb.wv, gb.wo = qlin(a.Wq), qlin(a.Wk), qlin(a.Wv), qlin(a.Wo)
			gb.qN, gb.kN, gb.qNEps, gb.kNEps = mk(a.QNorm).b, mk(a.KNorm).b, c.Eps, c.Eps
			gb.kC, gb.vC = mkCache(kvTokens*d.kvDim), mkValues(kvTokens*d.kvDim)
		} else {
			dn := layer.DeltaNet
			filters := make([]float32, len(dn.Conv))
			for ch := range convDim {
				for t := range c.ConvKernel {
					filters[t*convDim+ch] = dn.Conv[ch*c.ConvKernel+t]
				}
			}
			gb.dnet = &deltaNetBlock{
				out:     qlin(dn.Out),
				filters: mk(filters).b, timeBias: mk(dn.DtBias).b, rate: mk(dn.A).b, norm: mk(dn.Norm).b,
				state: zero(slots * c.ValueHeads * c.StateDim * c.StateDim),
			}
			if dn.QKVGate != nil {
				gb.dnet.qkv = qlin(dn.QKVGate)
			} else {
				gb.dnet.qkv, gb.dnet.z = qlin(dn.QKV), qlin(dn.Gate)
			}
			if dn.BetaAlphaF32 != nil {
				gb.dnet.betaAlpha = d.f32Lin(mk)(dn.BetaAlphaF32)
			} else if dn.BetaAlpha != nil {
				gb.dnet.betaAlpha = qlin(dn.BetaAlpha)
			} else {
				gb.dnet.betaAlpha = concat(dn.Beta, dn.Alpha)
			}
			gb.dnet.history[0] = zero(slots * (c.ConvKernel - 1) * convDim)
			if slots == 1 {
				gb.dnet.history[1] = zero((c.ConvKernel - 1) * convDim)
			}
		}
		if err != nil {
			d.Release()
			return nil, fmt.Errorf("nlp/gpu(%s): qwen35 layer %d: %w", ops.name, l, err)
		}
		d.blocks = append(d.blocks, gb)
	}
	if len(m.Norm) > 0 {
		d.gFinal = mk(m.Norm)
	}
	d.out = qlin(m.Out)
	d.allocScratch(mk)
	q35 := &qwen35Decoder{
		keyHeads: c.KeyHeads, valueHeads: c.ValueHeads, taps: c.ConvKernel,
		widths: qwen35ScratchWidths(c, m.Layers),
	}
	for i, f := range q35.step.fields() {
		if width := q35.widths[i]; width > 0 {
			*f = mk(make([]float32, width)).b
		}
	}
	d.qwen35 = q35
	if err != nil {
		d.Release()
		return nil, err
	}
	// Copy the mapped tensor descriptor so uploaded CPU layers can be collected.
	d.mappedEmbed = m.TokEmb
	return d, nil
}

// quantLinears returns a function that maps or uploads a projection. It does
// nothing after the first error, which it stores in err.
func (d *Decoder) quantLinears(ops backendOps, err *error) func(*nn.QuantLinear) linear {
	return func(w *nn.QuantLinear) linear {
		if *err != nil {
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
			*err = e
			return quantLinear{}
		}
		d.qweights = append(d.qweights, q)
		return quantLinear{w: q}
	}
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

// recordQwen35Block records one layer for the rows tokens starting at pos:
// dx += mixer(norm(dx)); dx += ffn(norm(dx)). When ffnRows < rows, only the
// last ffnRows residual rows continue: they are moved to the front before
// the feed-forward network.
func (d *Decoder) recordQwen35Block(r recorder, features *modelRecorders, s qwen35Scratch, b block, pos, rows, ffnRows int, verifyPair bool) error {
	if group := d.qwen35.mlx4PromptRecorder(r, rows); group != nil {
		group.SetGroupedExpertPrefill(true)
		defer group.SetGroupedExpertPrefill(false)
	}
	var e error
	if b.dnet != nil {
		e = d.recordQwen35DeltaNet(r, features.gatedDelta, s, b, pos, rows, verifyPair)
	} else {
		e = d.recordQwen35Attention(r, features, s, b, pos, rows, 0)
	}
	e = firstErr(e, recordBarrier(r))
	if ffnRows < rows {
		e = firstErr(e, r.Blit(d.dx.b, (rows-ffnRows)*d.d, d.dx.b, 0, ffnRows*d.d), recordBarrier(r))
	}
	return firstErr(e, d.recordQwen35FFN(r, features.experts, b, ffnRows, true), recordBarrier(r))
}

// IQ4_XS supports the same short scoring limit as MLX4 but differs
// on replay after longer multi-request prefills.
func qwen35MLX4Gates(raw *gguf.RawFileHandle, layers int) bool {
	for i := range layers {
		if raw.Tensors[fmt.Sprintf("blk.%d.ffn_gate.weight", i)].GGType != uint32(gguf.MLX4) {
			return false
		}
	}
	return layers > 0
}

func qwen35MLX4Experts(raw *gguf.RawFileHandle, layers int) bool {
	for i := range layers {
		for _, suffix := range []string{"gate", "up", "down"} {
			name := fmt.Sprintf("blk.%d.ffn_%s_exps.weight", i, suffix)
			if raw.Tensors[name].GGType != uint32(gguf.MLX4) {
				return false
			}
		}
	}
	return layers > 0
}

type groupedPrefillRecorder interface{ SetGroupedExpertPrefill(bool) }

const maxMLX4PromptRows = 255

// Short MLX4 prompts use FP32 dense projections together with grouped
// experts. Keep the existing path for decode and ordinary wide batches.
func (q *qwen35Decoder) mlx4PromptRecorder(r recorder, rows int) groupedPrefillRecorder {
	if !q.mlx4Experts || rows < groupedExpertRows || rows > maxMLX4PromptRows {
		return nil
	}
	group, _ := r.(groupedPrefillRecorder)
	return group
}

// Smaller expert groups were qualified with FP32 dense Q8 projections.
func qwen35Q8BlockMatrices(raw *gguf.RawFileHandle) bool {
	found := false
	for name, w := range raw.Tensors {
		if !strings.HasPrefix(name, "blk.") || len(w.Shape) != 2 || min(w.Shape[0], w.Shape[1]) < 512 {
			continue
		}
		outputs, inputs := w.Shape[0], w.Shape[1]
		if w.GGType != uint32(gguf.Q8_0) || outputs%64 != 0 || inputs%32 != 0 ||
			(outputs != 2048 && inputs != 2048) {
			return false
		}
		found = true
	}
	return found
}

// Keep the regular expert path for decode and mixed or multi-prompt batches.
func (d *Decoder) recordQwen35FFN(r recorder, experts expertMixRecorder, b block, rows int, singlePrompt bool) error {
	if singlePrompt && d.qwen35.groupedExpertPrefill && rows > 64 && rows < 128 {
		if group, ok := r.(groupedPrefillRecorder); ok {
			group.SetGroupedExpertPrefill(true)
			defer group.SetGroupedExpertPrefill(false)
		}
	}
	if d.qwen35.qwen4 != nil { // the input is ready in d.xn
		if b.moeRouter != nil {
			return d.recordMoE(r, experts, b, d.xn.b, rows, nil)
		}
		return d.recordFFN(r, b, d.xn.b, rows)
	}
	return d.recordFFNSublayer(r, experts, b, rows)
}

// recordQwen35MixerNorm writes the mixer's input to d.xn. Qwen4 has already
// put it there.
func (d *Decoder) recordQwen35MixerNorm(r recorder, b block, rows int) error {
	if b.gAttn == nil {
		return nil
	}
	return d.recordAttnNorm(r, b, rows)
}

func (d *Decoder) recordQwen35DeltaGate(r recorder, gd gatedDeltaRecorder, s qwen35Scratch, n *deltaNetBlock, z buffer, rows, stride, offset int) error {
	if d.qwen35.qwen4 == nil {
		return gd.GatedDeltaOutputSiLU128(s.out, z, n.norm, s.out, rows, d.qwen35.valueHeads, stride, offset, d.eps)
	}
	sigmoid, ok := r.(interface {
		GatedDeltaOutput128(input, gate, gain, out buffer, tokens, heads, gateStride, gateOffset int, eps float32) error
	})
	if !ok {
		return missingRecorderFeature(d.ops.name, "a sigmoid delta gate")
	}
	return sigmoid.GatedDeltaOutput128(s.out, z, n.norm, s.out, rows, d.qwen35.valueHeads, stride, offset, d.eps)
}

func (d *Decoder) recordQwen35DeltaInputs(r recorder, s qwen35Scratch, b block, rows int) (buffer, int, int, int, error) {
	q, n := d.qwen35, b.dnet
	convDim := (2*q.keyHeads + q.valueHeads) * 128
	z, qkvStride, gateStride, gateOffset := s.z, convDim, q.valueHeads*128, 0
	var e error
	var fusedBetaAlpha bool
	if rows == 1 && b.gAttn != nil && !d.lnBias && !d.postNorm && !d.parallelTwoNorm {
		switch projection := n.betaAlpha.(type) {
		case quantLinear:
			if fused, ok := r.(rmsNormProjectionRecorder); ok {
				fusedBetaAlpha, e = fused.RMSNormProjection(d.dx.b, b.gAttn, projection.w, d.xn.b, s.betaAlpha, d.eps)
			}
		case f32Linear:
			if fused, ok := r.(rmsNormMatVecRecorder); ok {
				fusedBetaAlpha, e = fused.RMSNormMatVec(d.dx.b, b.gAttn, projection.w, d.xn.b, s.betaAlpha, projection.k, projection.n, d.eps)
			}
		}
		if e != nil {
			return nil, 0, 0, 0, e
		}
	}
	if !fusedBetaAlpha {
		e = d.recordQwen35MixerNorm(r, b, rows)
	}
	e = firstErr(e, recordBarrier(r), n.qkv.record(r, d.xn.b, s.qkv, rows))
	if n.z != nil {
		e = firstErr(e, n.z.record(r, d.xn.b, s.z, rows))
	} else {
		// The gate is the trailing band of each packed projection row.
		qkvStride += gateStride
		z, gateStride, gateOffset = s.qkv, qkvStride, convDim
	}
	if !fusedBetaAlpha {
		e = firstErr(e, n.betaAlpha.record(r, d.xn.b, s.betaAlpha, rows))
	}
	return z, qkvStride, gateStride, gateOffset, e
}

func (d *Decoder) recordQwen35DeltaNet(r recorder, gd gatedDeltaRecorder, s qwen35Scratch, b block, pos, rows int, verifyPair bool) error {
	q, n := d.qwen35, b.dnet
	convDim := (2*q.keyHeads + q.valueHeads) * 128
	keep := q.taps - 1 // conv window rows
	// Window parity follows the position, so a decode step pre-encoded for
	// pos+rows reads the window this call leaves.
	read, write := n.history[pos%2], n.history[(pos+rows)%2]
	z, qkvStride, gateStride, gateOffset, e := d.recordQwen35DeltaInputs(r, s, b, rows)
	e = firstErr(e,
		recordBarrier(r),
		gd.PrepareGatedDelta128(s.qkv, s.betaAlpha, n.filters, read, n.timeBias, n.rate,
			s.q, s.k, s.v, s.decay, s.beta, rows, q.keyHeads, q.valueHeads, q.taps, qkvStride),
	)
	if verifyPair {
		pair, ok := r.(gatedDeltaPairRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu(%s): missing two-row Qwen3.5 verifier", d.ops.name)
		}
		first := n.history[1-pos%2]
		e = firstErr(e,
			recordBarrier(r),
			recordQwen35History(r, s.qkv, read, first, 1, keep, convDim, qkvStride, 0, 0, 0),
			recordBarrier(r),
			recordQwen35History(r, s.qkv, first, read, 1, keep, convDim, qkvStride, 1, 0, 0),
			pair.GatedDeltaPair128(s.q, s.k, s.v, s.decay, s.beta, n.state, n.pair[0], n.pair[1], s.out, q.keyHeads, q.valueHeads),
		)
	} else {
		// An even batch may retain rows from the active history. Assemble
		// that window in the inactive buffer before replacing it.
		shortEven := rows%2 == 0 && rows < keep
		if rows%2 == 0 {
			e = firstErr(e, recordBarrier(r))
			if shortEven {
				write = n.history[1-pos%2]
			}
		}
		e = firstErr(e, recordQwen35History(r, s.qkv, read, write, rows, keep, convDim, qkvStride, 0, 0, 0))
		if shortEven {
			e = firstErr(e, recordBarrier(r), r.Blit(write, 0, read, 0, keep*convDim))
		}
		e = firstErr(e, recordBarrier(r),
			gd.GatedDelta128(s.q, s.k, s.v, s.decay, s.beta, n.state, s.out, rows, q.keyHeads, q.valueHeads))
	}
	return firstErr(e,
		recordBarrier(r),
		gd.GatedDeltaOutputSiLU128(s.out, z, n.norm, s.out, rows, q.valueHeads, gateStride, gateOffset, d.eps),
		recordBarrier(r),
		n.out.recordAdd(r, s.out, d.mo.b, d.dx.b, rows, d.d),
	)
}

func recordQwen35History(r recorder, qkv, read, write buffer, rows, keep, width, stride, offset, readOff, writeOff int) error {
	fresh := min(rows, keep)
	if fresh < keep {
		if err := r.Blit(read, readOff+fresh*width, write, writeOff, (keep-fresh)*width); err != nil {
			return err
		}
	}
	src, dst := (offset+rows-fresh)*stride, writeOff+(keep-fresh)*width
	if fresh == 1 || stride == width {
		return r.Blit(qkv, src, write, dst, fresh*width)
	}
	return r.Copy2D(qkv, src, stride, write, dst, width, fresh, width)
}

func (d *Decoder) recordQwen35AttentionInputs(r recorder, s qwen35Scratch, b block, rows int) error {
	hd := d.dk
	e := firstErr(
		d.recordQwen35MixerNorm(r, b, rows),
		recordBarrier(r),
		b.wq.record(r, d.xn.b, s.qg, rows),
		b.wk.record(r, d.xn.b, d.k.b, rows),
		b.wv.record(r, d.xn.b, d.v_.b, rows),
		recordBarrier(r),
	)
	if e != nil {
		return e
	}
	if gated, ok := r.(interface {
		GatedQKHeadNorm(qg, q, k, qGain, kGain buffer, rows, headsQ, headsK, dim int, qEps, kEps float32) error
	}); ok && !d.qkNormFull && b.qN != nil && b.kN != nil {
		return firstErr(gated.GatedQKHeadNorm(s.qg, d.q.b, d.k.b, b.qN, b.kN, rows, d.h, d.kvH, hd, b.qNEps, b.kNEps), recordBarrier(r))
	}
	// Each head's projection row is [query | gate].
	if err := r.Copy2D(s.qg, 0, 2*hd, d.q.b, 0, hd, rows*d.h, hd); err != nil {
		return err
	}
	if used, err := d.recordQKHeads(r, b, d.q.b, d.k.b, rows, d.qDim, d.kvDim, 0); err != nil {
		return err
	} else if !used {
		return fmt.Errorf("nlp/gpu(%s): recorder lacks per-head query/key normalization", d.ops.name)
	}
	return nil
}

func (d *Decoder) recordQwen35Attention(r recorder, features *modelRecorders, s qwen35Scratch, b block, pos, rows, kvOff int) error {
	if err := d.recordQwen35AttentionInputs(r, s, b, rows); err != nil {
		return err
	}

	// The first prompt chunk attends over its own float32 keys and values
	// when the head fits the float32 kernels; otherwise, and for later
	// chunks and decode steps, attention reads the compact cache.
	keys, values, storage := b.kC, b.vC, d.kvStorage
	if pos == 0 && rows > 1 && d.kvStorage != kvF32 && d.dk <= maxF32AttentionHead {
		keys, values, storage = d.k.b, d.v_.b, kvF32
	}
	if err := d.recordQwen35Rotary(r, s, b, rows, pos); err != nil {
		return err
	}
	if err := firstErr(
		d.recordKVPairBlit(r, d.k.b, 0, d.v_.b, 0, b.kC, b.vC, kvOff+pos*d.kvDim, rows*d.kvDim),
		recordBarrier(r),
	); err != nil {
		return err
	}
	if kvOff != 0 && storage == kvF16 {
		slot, ok := r.(qwen35SlotRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu: Metal recorder lacks slot attention")
		}
		if err := slot.MHAF16KVSlot(d.q.b, keys, values, d.attn.b, 0, kvOff, rows, pos+rows, d.h, d.kvH, d.dk, d.scale); err != nil {
			return err
		}
	} else if err := d.recordMHAStorage(r, features, d.q.b, keys, values, d.attn.b, nil, rows, pos+rows, 0, storage); err != nil {
		return err
	}
	return d.recordQwen35AttentionOutput(r, s, b, rows)
}

func (d *Decoder) recordQwen35AttentionOutput(r recorder, s qwen35Scratch, b block, rows int) error {
	if err := recordBarrier(r); err != nil {
		return err
	}
	// Each projected head holds [query | gate]. Read its second half
	// directly and process only active rows, even after a large prefill.
	if gate, ok := r.(headGateRecorder); ok {
		if err := gate.SigmoidHeadGate(d.attn.b, s.qg, d.dk, rows*d.h, 2*d.dk); err != nil {
			return err
		}
	} else {
		// Attention has consumed the queries, so reuse their storage.
		if err := firstErr(
			r.Copy2D(s.qg, d.dk, 2*d.dk, d.q.b, 0, d.dk, rows*d.h, d.dk),
			recordBarrier(r),
			r.Unary(d.q.b, d.q.b, unarySigmoid),
			recordBarrier(r),
			d.binElem(r, d.attn.b, d.q.b, d.attn.b, binaryMul, rows, d.qDim),
		); err != nil {
			return err
		}
	}
	return firstErr(recordBarrier(r), d.recordOProj(r, b, rows))
}
