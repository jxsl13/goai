package llamagpu

import (
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// Decoder is the legacy name for [gpu.Decoder].
type Decoder = gpu.Decoder

// GPTDecoder is the legacy name for [gpu.GPTDecoder].
type GPTDecoder = gpu.GPTDecoder

// GPUBert is the legacy name for [gpu.BertEncoder].
type GPUBert = gpu.BertEncoder

// GPUT5 is the legacy name for [gpu.T5Encoder].
type GPUT5 = gpu.T5Encoder

// GPUT5Decoder is the legacy name for [gpu.T5Decoder].
type GPUT5Decoder = gpu.T5Decoder

// HiddenStepper is the legacy name for [gpu.HiddenStepper].
type HiddenStepper = gpu.HiddenStepper

// MedusaGenerate calls [gpu.MedusaGenerate].
func MedusaGenerate(dec HiddenStepper, heads *nlp.MedusaHeads, prompt []int, maxNew int, epsilon, delta float64) ([]int, nlp.SpecStats, error) {
	return gpu.MedusaGenerate(dec, heads, prompt, maxNew, epsilon, delta)
}

// PromptLookupGenerate calls [gpu.PromptLookupGenerate].
func PromptLookupGenerate(target Stepper, prompt []int, maxNew, maxNgram, draftLen int, s *nlp.Sampler, seed uint64) ([]int, nlp.SpecStats, error) {
	return gpu.PromptLookupGenerate(target, prompt, maxNew, maxNgram, draftLen, s, seed)
}

// SpeculativeGenerate calls [gpu.SpeculativeGenerate].
func SpeculativeGenerate(target, draft Stepper, prompt []int, maxNew, lookahead int, s *nlp.Sampler, seed uint64) ([]int, nlp.SpecStats, error) {
	return gpu.SpeculativeGenerate(target, draft, prompt, maxNew, lookahead, s, seed)
}

// Stepper is the legacy name for [gpu.Stepper].
type Stepper = gpu.Stepper
