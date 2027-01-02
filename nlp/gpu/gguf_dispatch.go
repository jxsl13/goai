package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/ggufdispatch"
	"github.com/jxsl13/goai/nlp"
)

type ggufDecoder func(*gguf.RawFileHandle, int) (*Decoder, error)

type metalGGUFDecoder struct {
	defaultCache     ggufDecoder
	fullCache        ggufDecoder
	fullF16Cache     ggufDecoder
	floatLatentCache ggufDecoder
}

// MetalGGUFOption configures a model loaded by [NewMetalFromGGUF].
type MetalGGUFOption func(*metalGGUFConfig)

type metalGGUFConfig struct {
	selectCache         func(metalGGUFDecoder) ggufDecoder
	deepSeekPrefixCache bool
}

// WithFullMetalGGUFKV selects DeepSeek-V2's reconstructed float32 KV cache.
func WithFullMetalGGUFKV() MetalGGUFOption {
	return func(c *metalGGUFConfig) {
		c.selectCache = func(d metalGGUFDecoder) ggufDecoder { return d.fullCache }
	}
}

// WithFullF16MetalGGUFKV selects DeepSeek-V2's reconstructed binary16 KV cache.
// It stores one key and value per head at half the size of the full float32 cache.
func WithFullF16MetalGGUFKV() MetalGGUFOption {
	return func(c *metalGGUFConfig) {
		c.selectCache = func(d metalGGUFDecoder) ggufDecoder { return d.fullF16Cache }
	}
}

// WithFloatLatentMetalGGUFKV selects DeepSeek-V2's shared float32 latent cache.
func WithFloatLatentMetalGGUFKV() MetalGGUFOption {
	return func(c *metalGGUFConfig) {
		c.selectCache = func(d metalGGUFDecoder) ggufDecoder { return d.floatLatentCache }
	}
}

// WithDeepSeekPrefixCache reuses the direct DeepSeek-V2 decoder's KV prefix
// in Generate, StepNLast and StepNLastInto at position zero, and during the
// cache-only prefill of speculative decoders. It retains the previous prompt
// IDs and up to one host vocabulary row. Partial hits end on
// matching cold prefill boundaries.
func WithDeepSeekPrefixCache() MetalGGUFOption {
	return func(c *metalGGUFConfig) { c.deepSeekPrefixCache = true }
}

// NewMetalFromGGUF selects a quantized Metal decoder by architecture.
// It uses a binary16 latent cache for DeepSeek-V2 by default.
// Keep raw open until Decoder.Release.
func NewMetalFromGGUF(raw *gguf.RawFileHandle, contextLimit int, opts ...MetalGGUFOption) (*Decoder, error) {
	entry, err := ggufdispatch.Select(raw, "nlp/gpu(metal)", metalGGUFDecoders)
	if err != nil {
		return nil, err
	}
	var cfg metalGGUFConfig
	for _, opt := range opts {
		opt(&cfg)
	}
	load := entry.defaultCache
	if cfg.selectCache != nil {
		load = cfg.selectCache(entry)
		if load == nil {
			return nil, fmt.Errorf("nlp/gpu(metal): KV cache option is only supported for DeepSeek-V2")
		}
	}
	if cfg.deepSeekPrefixCache && ggufdispatch.Family(raw) != "deepseek2" {
		return nil, fmt.Errorf("nlp/gpu(metal): prefix KV cache option requires a DeepSeek-V2 model")
	}
	d, err := load(raw, contextLimit)
	if err == nil && cfg.deepSeekPrefixCache {
		d.mlaPrefix = new(mlaPromptCache)
	}
	return d, err
}

var metalGGUFDecoders = func() map[string]metalGGUFDecoder {
	qwen := metalGGUFDecoder{defaultCache: func(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
		return NewQuantQwen35MetalFromGGUF(raw, limit)
	}}
	loaders := map[string]metalGGUFDecoder{
		"gemma3":         {defaultCache: newGemma3Metal},
		"gemma4":         {defaultCache: newGemma4Metal},
		"gpt-oss":        {defaultCache: newGPTOSSMetal},
		"k2-horizon":     {defaultCache: NewQuantMetalFromGGUF},
		"hunyuan-dense":  {defaultCache: NewQuantMetalFromGGUF},
		"lfm2":           {defaultCache: newLFMMetal},
		"lfm2moe":        {defaultCache: newLFMMetal},
		"lfm3":           {defaultCache: newLFMMetal},
		"spark2_5":       {defaultCache: newSparkMetal},
		"mixtral":        {defaultCache: NewQuantMixtralMetalFromGGUF},
		"nemotron":       {defaultCache: newNemotronMetal},
		"nemotron_h":     {defaultCache: newNemotronHMetal},
		"nemotron_h_moe": {defaultCache: newNemotronHMetal},
		"qwen2moe":       {defaultCache: NewQuantQwen2MoEMetalFromGGUF},
		"qwen3moe":       {defaultCache: NewQuantQwen3MoEMetalFromGGUF},
		"qwen35":         qwen,
		"qwen35moe":      qwen,
		"inkling2_loop":  {defaultCache: newInkling2Metal},
		"deepseek2": {
			defaultCache: NewQuantDeepSeekV2F16LatentMetalFromGGUF,
			fullCache:    NewQuantDeepSeekV2MetalFromGGUF,
			fullF16Cache: func(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
				return newQuantDeepSeekV2MetalFromGGUF(raw, limit, false, kvF16, 1, metalBatchConfig{})
			},
			floatLatentCache: NewQuantDeepSeekV2LatentMetalFromGGUF,
		},
	}
	for arch := range denseGPUDecoders {
		loaders[arch] = metalGGUFDecoder{defaultCache: NewQuantMetalFromGGUF}
	}
	return loaders
}()

// NewBatchedMetalFromGGUF selects a batched Metal decoder by architecture.
// Keep raw open until the decoder has been closed.
func NewBatchedMetalFromGGUF(raw *gguf.RawFileHandle, maxSequences, contextLimit int, options ...MetalBatchOption) (gpudecode.BatchedLlama, error) {
	load, err := ggufdispatch.Select(raw, "nlp/gpu(metal batched)", batchedMetalGGUFDecoders)
	if err != nil {
		return nil, err
	}
	return load(raw, maxSequences, contextLimit, options...)
}

// MetalSupportsBatching reports whether the architecture has a batched Metal decoder.
func MetalSupportsBatching(architecture string) bool {
	return batchedMetalGGUFDecoders[architecture] != nil
}

var batchedMetalGGUFDecoders = func() map[string]func(*gguf.RawFileHandle, int, int, ...MetalBatchOption) (gpudecode.BatchedLlama, error) {
	loaders := map[string]func(*gguf.RawFileHandle, int, int, ...MetalBatchOption) (gpudecode.BatchedLlama, error){
		"deepseek2":  NewBatchedQuantMetalFromGGUF,
		"gemma3":     NewBatchedQuantMetalFromGGUF,
		"nemotron":   NewBatchedQuantMetalFromGGUF,
		"k2-horizon": NewBatchedQuantMetalFromGGUF,
		"qwen35":     NewBatchedQuantMetalFromGGUF,
		"qwen35moe":  NewBatchedQuantMetalFromGGUF,
		qwen4Arch:    NewBatchedQuantMetalFromGGUF,
	}
	for arch := range denseGPUDecoders {
		loaders[arch] = NewBatchedQuantMetalFromGGUF
	}
	return loaders
}()

// NewBatchedCUDAFromGGUF selects a batched CUDA decoder by architecture.
// Keep raw open until the decoder has been closed.
func NewBatchedCUDAFromGGUF(raw *gguf.RawFileHandle, maxSequences, contextLimit int, options ...CUDABatchOption) (gpudecode.BatchedLlama, error) {
	load, err := ggufdispatch.Select(raw, "nlp/gpu(cuda batched)", batchedCUDAGGUFDecoders)
	if err != nil {
		return nil, err
	}
	return load(raw, maxSequences, contextLimit, options...)
}

var batchedCUDAGGUFDecoders = map[string]func(*gguf.RawFileHandle, int, int, ...CUDABatchOption) (gpudecode.BatchedLlama, error){
	"llama": newBatchedLlamaCUDAFromGGUF,
}

// Encoder returns contextual states for independent input sequences.
// Do not call ForwardBatch or Release concurrently.
type Encoder interface {
	ForwardBatch([][]int) ([][]float32, error)
	Release()
}

// NewMetalEncoderFromGGUF selects a Metal encoder by architecture.
// Keep raw open until the encoder has been released.
func NewMetalEncoderFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (Encoder, error) {
	load, err := ggufdispatch.Select(raw, "nlp/gpu(metal encoder)", metalGGUFEncoders)
	if err != nil {
		return nil, err
	}
	return load(raw, contextLimit)
}

var metalGGUFEncoders = map[string]func(*gguf.RawFileHandle, int) (Encoder, error){
	"gemma-embedding": newGemmaEmbeddingMetal,
	"bert": func(raw *gguf.RawFileHandle, limit int) (Encoder, error) {
		encoder, err := newBertMetalFromGGUF(raw, limit)
		if err != nil {
			return nil, err
		}
		return encoder, nil
	},
	"qwen3": func(raw *gguf.RawFileHandle, limit int) (Encoder, error) {
		if raw.Metadata["qwen3.attention.causal"] == false {
			return nil, fmt.Errorf("nlp/gpu: Qwen3 embedding requires causal attention")
		}
		decoder, err := NewQuantMetalFromGGUF(raw, limit)
		if err != nil {
			return nil, err
		}
		return &causalMetalEncoder{decoder: decoder}, nil
	},
}

// NewCUDAFromGGUF selects a quantized CUDA decoder for a Llama-style GGUF.
// Keep raw open until Decoder.Release.
func NewCUDAFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	return newDenseDecoderFromGGUF(raw, contextLimit, "nlp/gpu(cuda)", NewQuantCUDA)
}

// NewVulkanFromGGUF selects a quantized Vulkan decoder by architecture.
// Keep raw open until Decoder.Release.
func NewVulkanFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	load, err := ggufdispatch.Select(raw, "nlp/gpu(vulkan)", vulkanGGUFDecoders)
	if err != nil {
		return nil, err
	}
	return load(raw, contextLimit)
}

var denseGPUDecoders = map[string]func(map[string]any, map[string]gguf.QuantTensor) (*nlp.QuantLlama, error){
	"granite":   nlp.QuantGraniteFromGGUF,
	"llama":     nlp.QuantLlamaFromGGUF,
	"paddleocr": nlp.QuantPaddleOCRFromGGUF,
	"phi3":      nlp.QuantPhi3FromGGUF,
	"qwen2":     nlp.QuantQwen2FromGGUF,
	"qwen3":     nlp.QuantQwen3FromGGUF,
	"qwen3vl":   nlp.QuantQwen3ASRFromGGUF,
}

var vulkanGGUFDecoders = func() map[string]ggufDecoder {
	loaders := map[string]ggufDecoder{"qwen35": NewQuantQwen35VulkanFromGGUF}
	for arch, load := range denseGPUDecoders {
		loaders[arch] = func(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
			return loadDenseGPUDecoder(raw, limit, "nlp/gpu(vulkan)", load, NewQuantVulkan)
		}
	}
	return loaders
}()

func newDenseDecoderFromGGUF(raw *gguf.RawFileHandle, contextLimit int, target string, newDecoder func(*nlp.QuantLlama) (*Decoder, error)) (*Decoder, error) {
	load, err := ggufdispatch.Select(raw, target, denseGPUDecoders)
	if err != nil {
		return nil, err
	}
	return loadDenseGPUDecoder(raw, contextLimit, target, load, newDecoder)
}

func loadDenseGPUDecoder(raw *gguf.RawFileHandle, contextLimit int, target string, load func(map[string]any, map[string]gguf.QuantTensor) (*nlp.QuantLlama, error), newDecoder func(*nlp.QuantLlama) (*Decoder, error)) (*Decoder, error) {
	dense, err := load(raw.Metadata, raw.Tensors)
	if err != nil {
		return nil, err
	}
	defer dense.Close()
	if contextLimit < 0 || contextLimit > dense.Config.Ctx {
		return nil, fmt.Errorf("%s: context limit %d outside [0,%d]", target, contextLimit, dense.Config.Ctx)
	}
	if contextLimit > 0 {
		dense.Config.Ctx = contextLimit
	}
	return newDecoder(dense)
}
