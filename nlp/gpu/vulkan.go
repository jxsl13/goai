package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/nlp"
)

func newVulkanOps() (backendOps, error) {
	be, _ := backend.Get(backend.Vulkan)
	dev, ok := be.(gpudecode.RecorderFactory)
	if !ok {
		return backendOps{}, fmt.Errorf("llamagpu: no vulkan GPU")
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
