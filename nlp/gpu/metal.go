package gpu

import (
	"fmt"
	"math"
	"os"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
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
	return backendOps{
		name:                 string(dev.Name()),
		asyncEncode:          true,
		newBuffer:            dev.NewDecodeBuffer,
		newRecorder:          func() (recorder, error) { return acquire(false) },
		uploadQWeight:        dev.UploadDecodeWeight,
		newProfilingRecorder: dev.NewDecodeProfilingRecorder,
	}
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
// combined with the batched-decode speedup (§T415). Metal.
func NewQuantMetal(m *nlp.QuantLlama) (*Decoder, error) {
	return newQuantMetal(m, false)
}

// NewQuantF16KV prepares a Metal decoder with an IEEE-binary16 K/V cache. It halves retained cache
// storage and uses half-reading Metal attention while Q/O and accumulation remain f32. The initial
// prompt still uses the established f32 FlashMM path as its K/V rows are converted into the cache.
// NewQuant and every non-Metal backend remain unchanged. The current M2-specialized path requires
// head dimension 64 and returns an explicit error for other geometries.
func NewQuantF16KV(m *nlp.QuantLlama) (*Decoder, error) {
	return newQuantMetal(m, true)
}

// NewQuantQ8KV prepares a Metal decoder with an eight-bit K/V cache.
// Each block of 32 values uses one binary16 scale. The cache uses 53.125%
// of the binary16 cache bytes. Quantization can change logits and tokens.
// The decoder requires 64-wide attention heads.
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
		if g == nil || u == nil || g.QT != u.QT || (g.QT != gguf.Q4_K && g.QT != gguf.Q6_K) ||
			g.In != u.In || g.Out != u.Out || g.Out > math.MaxInt32/2 || len(g.Weight) > math.MaxInt32-len(u.Weight) || g.In%256 != 0 || g.Out < 512 || g.Out%8 != 0 {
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
	ops.kvStorage = storage
	switch storage {
	case kvF16:
		ops.newKVBuffer = dev.NewDecodeF16KVBuffer
	case kvQ8:
		factory, ok := dev.(interface {
			NewDecodeQ8KVBuffer(int) (gpudecode.Buffer, error)
		})
		if !ok {
			return nil, fmt.Errorf("nlp/gpu: Metal driver has no Q8 KV buffer allocator")
		}
		ops.newKVBuffer = factory.NewDecodeQ8KVBuffer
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

// concurrentMetalDecodeEligible deliberately starts with the dense pre-norm Llama graph whose
// dependencies are explicit in encodeStep. Architectures with biased, parallel, post-norm, MoE,
// state-space, partial-RoPE, or fused FFN projection graphs retain the established recorder.
func concurrentMetalDecodeEligible(d *Decoder) bool {
	if d == nil || d.kvStorage == kvF32 || d.rwkv || d.mamba || d.mamba2 || d.jamba || d.mla ||
		d.postNorm || d.sandwich || d.parallelRes || d.parallelTwoNorm || d.qkNorm || d.noRope ||
		d.lnBias || d.ffnGELU || d.ffnReLU2 || d.ffnGEGLU || d.rotaryDim != d.dk ||
		d.attnCap != 0 || d.aliBiSlopes != nil || d.outBias != nil {
		return false
	}
	for i := range d.blocks {
		b := &d.blocks[i]
		if b.moeRouter != nil || b.qkvBias != nil || b.qBias != nil || b.kBias != nil || b.vBias != nil ||
			b.oBias != nil || b.fcBias != nil || b.projBias != nil {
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
	d.dropPending()
	oldNewRecorder, oldNewDecodeRecorder, oldAsyncEncode := d.ops.newRecorder, d.ops.newDecodeRecorder, d.ops.asyncEncode
	defer func() {
		d.ops.newRecorder = oldNewRecorder
		d.ops.newDecodeRecorder = oldNewDecodeRecorder
		d.ops.asyncEncode = oldAsyncEncode
	}()
	var profile backend.RecorderProfile
	d.ops.newRecorder = func() (recorder, error) {
		return d.ops.newProfilingRecorder(maxEvents, &profile)
	}
	d.ops.newDecodeRecorder = d.ops.newRecorder
	d.ops.asyncEncode = false
	logits, err := d.Step(token, pos)
	if err != nil {
		return nil, backend.RecorderProfile{}, err
	}
	return logits, profile, nil
}
