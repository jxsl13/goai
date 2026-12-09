//go:build vulkan && cgo

package llamagpu

import (
	_ "github.com/jxsl13/goai/backend/vulkan"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// NewGPTVulkan calls [gpu.NewGPTVulkan].
func NewGPTVulkan(m *nlp.GPT) (*GPTDecoder, error) {
	return gpu.NewGPTVulkan(m)
}

// NewQuantVulkan calls [gpu.NewQuantVulkan].
func NewQuantVulkan(m *nlp.QuantLlama) (*Decoder, error) {
	return gpu.NewQuantVulkan(m)
}

// NewVulkan calls [gpu.NewVulkan].
func NewVulkan(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewVulkan(m)
}
