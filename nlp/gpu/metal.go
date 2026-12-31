package gpu

import (
	"fmt"
	"math"
	"os"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

func metalFactory() (gpudecode.MetalFactory, error) {
	be, _ := backend.Get(backend.Metal)
	factory, ok := be.(gpudecode.MetalFactory)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: no metal GPU")
	}
	return factory, nil
}

// NewMetal uploads the model to the registered Metal driver and prepares its KV cache.
func NewMetal(m *nlp.Llama) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	return newDecoder(m, newMetalDecoderOps(dev))
}

func metalOpsWithPool(dev gpudecode.MetalFactory, acquire func(bool) (recorder, error)) backendOps {
	ops := backendOps{
		name:                 string(dev.Name()),
		asyncEncode:          true,
		newBuffer:            dev.NewDecodeBuffer,
		newRecorder:          func() (recorder, error) { return acquire(false) },
		uploadQWeight:        dev.UploadDecodeWeight,
		newProfilingRecorder: dev.NewDecodeProfilingRecorder,
	}
	if rows, ok := dev.(interface {
		DecodeWeightRows(gpudecode.Weight, int, int) (gpudecode.Weight, error)
	}); ok && dev.SupportsPackedSwiGLU() {
		ops.weightRows = rows.DecodeWeightRows
	}
	if allocator, ok := dev.(interface {
		NewDecodeF32Zeros(int) (gpudecode.Buffer, error)
	}); ok {
		ops.newZeroBuffer = allocator.NewDecodeF32Zeros
	}
	if scoped, ok := dev.(interface{ WithDecodeResources(func() error) error }); ok {
		ops.withDecodeResources = scoped.WithDecodeResources
	}
	if touch, ok := dev.(interface {
		TouchDecodeResources([]gpudecode.Buffer, []gpudecode.Weight) error
	}); ok {
		ops.touchResources = touch.TouchDecodeResources
	}
	return ops
}

func newMetalDecoderOps(dev gpudecode.MetalFactory) backendOps {
	return metalOpsWithPool(dev, dev.NewDecodeRecorderPool())
}

// NewGPTMetal prepares a GPT decoder on the registered Metal driver.
func NewGPTMetal(m *nlp.GPT) (*GPTDecoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	return newGPTDecoder(m, newMetalGPTOps(dev))
}

func newMetalGPTOps(dev gpudecode.MetalFactory) backendOps {
	acquire := dev.NewDecodeRecorderPool()
	return backendOps{
		name:                 string(dev.Name()),
		fusedF32QKV:          true,
		fusedBiasGELU:        os.Getenv("GOAI_METAL_GPT_BIAS_GELU") != "0",
		newBuffer:            dev.NewDecodeBuffer,
		newRecorder:          func() (recorder, error) { return acquire(false) },
		newProfilingRecorder: dev.NewDecodeProfilingRecorder,
	}
}

// NewQuantMetal uploads a quantized Llama (nlp.QuantizeLlama / nlp.QuantLlamaFromGGUF) with every
// projection as a device-resident quantized weight — the 4-8× smaller weights of quantization
// combined with the batched-decode speedup (§T415). Supported head widths use a binary16 KV cache.
func NewQuantMetal(m *nlp.QuantLlama) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	return newQuantWithMetalFactory(m, denseMetalKV(m), true, dev)
}

func denseMetalKV(model *nlp.QuantLlama) kvStorage {
	if compactKVHead(quantHeadDim(model)) {
		return kvF16
	}
	return kvF32
}

// NewQuantMetalFromGGUF serves a dense Llama-style model with a row-decoded embedding,
// mapped Metal weights where supported, and binary16 KV for eligible head
// widths. Prefill uses temporary expansion scratch. Keep raw open until
// Decoder.Release. A zero context limit uses the checkpoint's declared
// context size.
func NewQuantMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	return newQuantMetalFromGGUF(raw, contextLimit, 1, metalBatchConfig{})
}

func newQuantMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit, sequences int, pool metalBatchConfig) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	return newQuantOnMetal(dev, raw, contextLimit, sequences, pool)
}

func newQuantOnMetal(dev gpudecode.MetalFactory, raw *gguf.RawFileHandle, contextLimit, sequences int, pool metalBatchConfig) (*Decoder, error) {
	model, err := nlp.QuantDenseFromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	memory, err := denseMemoryProfile(raw, model, pool.lora...)
	if err != nil {
		return nil, err
	}
	if err := memory.placeCPUFFN(raw, pool.cpuFFN); err != nil {
		return nil, err
	}
	pooled := dev.NewDecodeRecorderPool()
	configure, err := pool.recorderSetup(dev, sequences)
	if err != nil {
		return nil, err
	}
	acquire := func(concurrent bool) (recorder, error) {
		return configure(pooled(concurrent))
	}
	ops := metalOpsWithPool(dev, acquire)
	ops.newProfilingRecorder = func(maxEvents int, dst *backend.RecorderProfile) (recorder, error) {
		return configure(dev.NewDecodeProfilingRecorder(maxEvents, dst))
	}
	if sequences > 1 {
		ops.groupQWeights = dev.GroupDecodeWeights
	}
	ops.mapQWeight, err = mappedMetalWeights(dev, raw)
	if err != nil {
		return nil, err
	}
	ops.hostFFN = pool.cpuFFN
	var layout metalKVLayout
	if pool.usesPagedKV() {
		paged, ok := dev.(interface{ PagedF16KVAvailable() bool })
		if !ok || !paged.PagedF16KVAvailable() {
			return nil, fmt.Errorf("nlp/gpu: paged KV requires Metal tier-2 argument buffers")
		}
		c := model.Config
		heads := c.KVHeads
		if heads == 0 {
			heads = c.Heads
		}
		layout, err = pool.poolLayout(heads, quantHeadDim(model), len(model.Blocks))
		if err != nil {
			return nil, err
		}
	}
	storage := denseMetalKV(model)
	budget, known := decoderMemoryBudget(dev)
	budget = memory.UnifiedBudget(math.MaxInt64, budget) // CPU blocks need no Metal memory
	request := contextLimit
	if request == 0 {
		request = memory.TrainedContext
		if memory.architecture == "k2-horizon" {
			request = min(request, 8192)
		}
	}
	context, err := memory.fitContext(request, memory.TrainedContext, sequences, storage, budget, known, layout.reserved)
	if err != nil {
		return nil, err
	}
	model.Config.Ctx = context
	switch storage {
	case kvF16:
		ops.kvStorage = kvF16
		if layout.q8 {
			ops.kvStorage = kvQ8
		}
		if layout.q4Values {
			ops.newKVValueBuffer = func(n int) (gpudecode.Buffer, error) {
				return layout.newValueBuffer(dev, layout.seed*metalKVPageTokens*(n/model.Config.Ctx))
			}
		}
		ops.newKVBuffer = func(n int) (gpudecode.Buffer, error) {
			if layout.seed > 0 {
				return layout.newBuffer(dev, layout.seed*metalKVPageTokens*(n/model.Config.Ctx))
			}
			if n < 1 || n > math.MaxInt32/sequences {
				return nil, fmt.Errorf("nlp/gpu: Metal KV cache for %d sequences exceeds buffer limits", sequences)
			}
			return dev.NewDecodeF16KVBuffer(sequences * n)
		}
	default:
		if sequences > 1 || layout.pages > 0 {
			return nil, fmt.Errorf("nlp/gpu: batched Metal needs a binary16 KV head width")
		}
	}
	d, err := newQuantDecoder(model, ops)
	if err != nil {
		return nil, err
	}
	d.metalKVLayout = layout
	d.ops.mapQWeight, d.ops.hostFFN = nil, nil
	if concurrentMetalDecodeEligible(d) {
		d.ops.newDecodeRecorder = func() (recorder, error) { return acquire(true) }
	}
	return d, nil
}

// firstMetalGate returns the gate projection of the first block whose
// feed-forward runs on the device, or nil.
func firstMetalGate(blocks []block) linear {
	for i := range blocks {
		if blocks[i].hostFFN == nil {
			return blocks[i].wG
		}
	}
	return nil
}

func mappedMetalWeights(dev gpudecode.MetalFactory, raw *gguf.RawFileHandle) (func(*nn.QuantLinear) (qweight, error), error) {
	mapper, ok := dev.(interface {
		MapDecodeWeight(*gguf.RawFileHandle, string) (gpudecode.Weight, error)
	})
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: Metal driver has no mapped weight support")
	}
	// Match weights by storage so a projection reordered by the loader
	// uses its new bytes instead of the original file rows.
	type projection struct {
		data       *byte
		rows, cols int
		quant      uint32
	}
	byData := make(map[projection]string, len(raw.Tensors))
	for name, tensor := range raw.Tensors {
		if len(tensor.Shape) == 2 && len(tensor.Data) > 0 {
			byData[projection{&tensor.Data[0], tensor.Shape[0], tensor.Shape[1], tensor.GGType}] = name
		}
	}
	return func(weight *nn.QuantLinear) (qweight, error) {
		if len(weight.Weight) == 0 {
			return nil, backend.ErrQuantUnsupported
		}
		id := projection{&weight.Weight[0], weight.Out, weight.In, uint32(weight.QT)}
		if name, ok := byData[id]; ok {
			return mapper.MapDecodeWeight(raw, name)
		}
		return nil, backend.ErrQuantUnsupported
	}, nil
}

func uncachedMetalRecorder(r recorder, err error) (recorder, error) {
	if err != nil {
		return nil, err
	}
	cache, ok := r.(interface{ DisableExpandedWeightCache() })
	if !ok {
		r.Free()
		return nil, fmt.Errorf("nlp/gpu: Metal recorder cannot disable the expanded weight cache")
	}
	cache.DisableExpandedWeightCache()
	return r, nil
}

// NewQuantF16KV prepares a Metal decoder with an IEEE-binary16 K/V cache. It halves retained cache
// storage and uses half-reading Metal attention while Q/O and accumulation remain f32. The initial
// prompt still uses the established f32 FlashMM path as its K/V rows are converted into the cache.
// The supported head widths are 64, 96, 128, and 256.
func NewQuantF16KV(m *nlp.QuantLlama) (*Decoder, error) {
	return newQuantMetal(m, true)
}

// NewQuantQ8KV prepares a Metal decoder with an eight-bit K/V cache.
// Each block of 32 values uses one binary16 scale. The cache uses 53.125%
// of the binary16 cache bytes. Quantization can change logits and tokens.
// The supported head widths are 64, 96, 128, and 256.
func NewQuantQ8KV(m *nlp.QuantLlama) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	return newQuantWithMetalFactory(m, kvQ8, true, dev)
}

func newQuantMetal(m *nlp.QuantLlama, f16KV bool) (*Decoder, error) {
	return newQuantMetalWithMixedQKV(m, f16KV, true)
}

func packedMetalGateUp(m *nlp.QuantLlama, dev gpudecode.MetalFactory) bool {
	if m == nil || len(m.Blocks) == 0 || !dev.SupportsPackedSwiGLU() {
		return false
	}
	for _, b := range m.Blocks {
		if b == nil || b.FFN == nil {
			return false
		}
		g, u := b.FFN.Gate, b.FFN.Up
		if g == nil || u == nil || g.QT != u.QT ||
			g.In != u.In || g.Out != u.Out || g.Out > math.MaxInt32/2 ||
			len(g.Weight) > math.MaxInt32-len(u.Weight) || g.In%256 != 0 || g.Out < 512 || g.Out%8 != 0 {
			return false
		}
		switch g.QT {
		case gguf.Q4_K, gguf.Q6_K, gguf.Q4_0, gguf.Q5_K, gguf.Q8_0:
		default:
			return false
		}
	}
	return true
}

// newQuantMetalWithMixedQKV is the production constructor plus a narrow control seam for the
// trained-model promotion campaign. Public constructors always enable the grouped path; tests can
// build the otherwise-identical established separate-projection arm without environment switches.
func newQuantMetalWithMixedQKV(m *nlp.QuantLlama, f16KV, mixedQKV bool) (*Decoder, error) {
	dev, err := metalFactory()
	if err != nil {
		return nil, err
	}
	storage := kvF32
	if f16KV {
		storage = kvF16
	}
	return newQuantWithMetalFactory(m, storage, mixedQKV, dev)
}

func newQuantWithMetalFactory(m *nlp.QuantLlama, storage kvStorage, mixedQKV bool, dev gpudecode.MetalFactory) (*Decoder, error) {
	acquire := dev.NewDecodeRecorderPool()
	ops := metalOpsWithPool(dev, acquire)
	ops.fusedGateUp = packedMetalGateUp(m, dev)
	if mixedQKV {
		ops.groupQWeights = dev.GroupDecodeWeights
	}
	if err := setMetalKVStorage(&ops, dev, storage); err != nil {
		return nil, err
	}
	d, err := newQuantDecoder(m, ops)
	if err != nil {
		return nil, err
	}
	if concurrentMetalDecodeEligible(d) {
		d.ops.newDecodeRecorder = func() (recorder, error) { return acquire(true) }
	}
	return d, nil
}

func setMetalKVStorage(ops *backendOps, dev gpudecode.MetalFactory, storage kvStorage) error {
	ops.kvStorage = storage
	switch storage {
	case kvF16:
		ops.newKVBuffer = dev.NewDecodeF16KVBuffer
	case kvQ8:
		factory, ok := dev.(interface {
			NewDecodeQ8KVBuffer(int) (gpudecode.Buffer, error)
		})
		if !ok {
			return fmt.Errorf("nlp/gpu: Metal driver has no Q8 KV buffer allocator")
		}
		ops.newKVBuffer = factory.NewDecodeQ8KVBuffer
	}
	return nil
}

// concurrentMetalDecodeEligible selects the dense pre-norm Llama, Qwen2 and Qwen3 graphs,
// whose dependencies are explicit in encodeStep and recordLayer. Architectures with parallel,
// post-norm, MoE, state-space, partial-RoPE, or fused FFN projection graphs retain the
// established recorder.
func concurrentMetalDecodeEligible(d *Decoder) bool {
	if !denseMetalBatchEligible(d) || d.sandwich || d.qkNormFull || d.profiledRotary || d.waitsForHost() {
		return false
	}
	for i := range d.blocks {
		b := &d.blocks[i]
		// Only the paired head norm sets its own barriers.
		if (b.qN == nil) != (b.kN == nil) {
			return false
		}
	}
	return true
}

func denseMetalBatchEligible(d *Decoder) bool {
	// Nemotron pairs biased LayerNorm with squared ReLU. Both sublayers
	// use the ordinary residual path and support multiple rows.
	if d == nil || d.kvStorage == kvF32 || d.rwkv || d.mamba || d.mamba2 || d.jamba || d.mla ||
		d.postNorm || d.sandwich != d.ffnGeGLUTanh || d.parallelRes || d.parallelTwoNorm || d.noRope ||
		d.lnBias != d.ffnReLU2 || d.ffnGELU || d.ffnGEGLU || (d.rotaryDim != d.dk && !d.profiledRotary) ||
		d.attnCap != 0 || d.aliBiSlopes != nil || d.outBias != nil {
		return false
	}
	for i := range d.blocks {
		b := &d.blocks[i]
		if b.attentionSinks != nil || b.qkNormAfterRoPE || b.moeRouter != nil || b.oBias != nil || b.fcBias != nil || b.projBias != nil {
			return false
		}
	}
	return true
}

// ProfileMetalStep runs one ordinary Decoder.Step through an opt-in Metal timestamp recorder and
// returns both its logits and per-encoder GPU durations. It disables next-step pre-encoding for
// this diagnostic call so exactly one command buffer is attributed, then restores the decoder's
// production recorder factory. Any pending pre-encoded step is discarded; Decoder is already
// documented as not safe for concurrent use.
func (d *Decoder) ProfileMetalStep(token, pos, maxEvents int) ([]float32, backend.RecorderProfile, error) {
	if d.ops.name != string(backend.Metal) || d.ops.newProfilingRecorder == nil {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: ProfileMetalStep requires the Metal backend, got %s", d.ops.name)
	}
	if pos < 0 || pos >= d.maxLen {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu(%s): pos %d out of [0,%d)", d.ops.name, pos, d.maxLen)
	}
	if token < 0 || token >= d.v {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu(%s): token %d out of vocab %d", d.ops.name, token, d.v)
	}
	if maxEvents < 1 || maxEvents > 2048 {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: ProfileMetalStep maxEvents=%d outside [1,2048]", maxEvents)
	}
	return d.profileMetal(maxEvents, false, func() ([]float32, error) { return d.Step(token, pos) })
}

// ProfileMetalStepN runs one Decoder.StepNLast over tokens at pos, as a prefill chunk, through the
// same timestamp recorder as ProfileMetalStep and returns the last row's logits. It fails when the
// chunk spans more than one command buffer, because the profile would then cover only part of it.
func (d *Decoder) ProfileMetalStepN(tokens []int, pos, maxEvents int) ([]float32, backend.RecorderProfile, error) {
	if d.ops.name != string(backend.Metal) || d.ops.newProfilingRecorder == nil {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: ProfileMetalStepN requires the Metal backend, got %s", d.ops.name)
	}
	if len(tokens) == 0 || pos < 0 || pos+len(tokens) > d.maxLen {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu(%s): rows [%d,%d) out of [0,%d)", d.ops.name, pos, pos+len(tokens), d.maxLen)
	}
	if maxEvents < 1 || maxEvents > 2048 {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: ProfileMetalStepN maxEvents=%d outside [1,2048]", maxEvents)
	}
	return d.profileMetal(maxEvents, true, func() ([]float32, error) {
		// Record the model pass even if the caller enabled prompt reuse.
		out := make([]float32, d.v)
		if err := d.runPrefill(tokens, pos, true, false, out); err != nil {
			return nil, err
		}
		return out, nil
	})
}

func (d *Decoder) profileMetal(maxEvents int, single bool, run func() ([]float32, error)) ([]float32, backend.RecorderProfile, error) {
	d.dropPending()
	oldNewRecorder, oldNewDecodeRecorder, oldAsyncEncode := d.ops.newRecorder, d.ops.newDecodeRecorder, d.ops.asyncEncode
	defer func() {
		d.ops.newRecorder = oldNewRecorder
		d.ops.newDecodeRecorder = oldNewDecodeRecorder
		d.ops.asyncEncode = oldAsyncEncode
	}()
	var profile backend.RecorderProfile
	recorders := 0
	d.ops.newRecorder = func() (recorder, error) {
		recorders++
		return d.ops.newProfilingRecorder(maxEvents, &profile)
	}
	d.ops.newDecodeRecorder = d.ops.newRecorder
	d.ops.asyncEncode = false
	logits, err := run()
	if err != nil {
		return nil, backend.RecorderProfile{}, err
	}
	if single && recorders != 1 {
		return nil, backend.RecorderProfile{}, fmt.Errorf("nlp/gpu: profiled call used %d command buffers, want 1", recorders)
	}
	return logits, profile, nil
}
