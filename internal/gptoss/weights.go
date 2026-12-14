// Package gptoss describes the validated weights shared by the CPU and Metal decoders.
package gptoss

import (
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
)

type Weights struct {
	Dim, Context, Heads, KVHeads, HeadDim, TopK int
	Epsilon, RotaryGain, ExpertScale            float32
	Frequencies                                 [2][]float64
	Embedding                                   gguf.QuantTensor
	FinalNorm                                   []float32
	Output                                      *nn.QuantLinear
	Layers                                      []Layer
}

type Layer struct {
	Query, Key, Value, Output                 *nn.QuantLinear
	QueryBias, KeyBias, ValueBias, OutputBias []float32
	AttentionNorm, FFNNorm, Sinks, RouterBias []float32
	GateBias, UpBias, DownBias                []float32
	Experts                                   []*nn.QuantSwiGLU
	Hidden, Window                            int
}
