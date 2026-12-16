package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func vulkanFactory() (gpudecode.RecorderFactory, error) {
	be, _ := backend.Get(backend.Vulkan)
	dev, ok := be.(gpudecode.RecorderFactory)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: no vulkan GPU")
	}
	return dev, nil
}

func newVulkanOps() (backendOps, error) {
	dev, err := vulkanFactory()
	if err != nil {
		return backendOps{}, err
	}
	return recorderOps(dev), nil
}

// NewVulkan uploads m's weights into vulkan device buffers and prepares a KV cache up to
// m.Config.Ctx tokens — the vulkan variant of the batched decode (decode is dispatch-bound on
// vulkan too; §T390 measured 6.15× batched-vs-per-op at the recorder level).
func NewVulkan(m *nlp.Llama) (*Decoder, error) {
	ops, err := newVulkanOps()
	if err != nil {
		return nil, err
	}
	return newDecoder(m, ops)
}

// NewGPTVulkan uploads an nlp.GPT's weights into vulkan device buffers for batched decoding —
// the vulkan variant of NewGPT (§T422).
func NewGPTVulkan(m *nlp.GPT) (*GPTDecoder, error) {
	ops, err := newVulkanOps()
	if err != nil {
		return nil, err
	}
	return newGPTDecoder(m, ops)
}

// NewQuantVulkan uploads a quantized Llama with every projection as a device-resident quantized
// weight — the vulkan variant of NewQuant (§T415).
func NewQuantVulkan(m *nlp.QuantLlama) (*Decoder, error) {
	ops, err := newVulkanOps()
	if err != nil {
		return nil, err
	}
	return newQuantDecoder(m, ops)
}

// NewQuantQwen35VulkanFromGGUF serves dense Qwen3.5-family GGUFs using
// resident Vulkan weights, a float32 KV cache and 512-row prefill chunks.
// A zero context limit selects up to 8192 tokens, capped by the checkpoint
// and available device memory. Keep raw open until Decoder.Release.
func NewQuantQwen35VulkanFromGGUF(raw *gguf.RawFileHandle, contextLimit int) (*Decoder, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp/gpu(vulkan): nil Qwen3.5 GGUF")
	}
	dev, err := vulkanFactory()
	if err != nil {
		return nil, err
	}
	if caps, ok := dev.(interface{ SupportsGatedDelta128() bool }); !ok || !caps.SupportsGatedDelta128() {
		return nil, missingRecorderFeature(string(dev.Name()), "gated delta step")
	}
	model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	for _, layer := range model.Layers {
		if layer.MoE != nil {
			return nil, missingRecorderFeature(string(dev.Name()), "Qwen3.5 routed experts")
		}
	}
	memory, err := hybridMemoryProfile(raw, model)
	if err != nil {
		return nil, err
	}
	budget, known := decoderMemoryBudget(dev)
	ctx, err := memory.fitContext(contextLimit, qwen35DefaultContext, 1, kvF32, budget, known, 0)
	if err != nil {
		return nil, err
	}
	d, err := newQwen35Decoder(model, ctx, 1, recorderOps(dev), nil)
	if err != nil {
		return nil, err
	}
	d.mappedEmbed = &model.TokEmb
	d.qwen35.prefillRows = 512
	return d, nil
}
