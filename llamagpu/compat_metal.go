//go:build darwin && cgo

package llamagpu

import (
	_ "github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// New calls [gpu.NewMetal].
func New(m *nlp.Llama) (*Decoder, error) {
	return gpu.NewMetal(m)
}

// NewGPT calls [gpu.NewGPTMetal].
func NewGPT(m *nlp.GPT) (*GPTDecoder, error) {
	return gpu.NewGPTMetal(m)
}

// NewQuant calls [gpu.NewQuantMetal].
func NewQuant(m *nlp.QuantLlama) (*Decoder, error) {
	return gpu.NewQuantMetal(m)
}

// NewQuantF16KV calls [gpu.NewQuantF16KV].
func NewQuantF16KV(m *nlp.QuantLlama) (*Decoder, error) {
	return gpu.NewQuantF16KV(m)
}
