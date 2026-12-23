// Package spark describes the validated checkpoint weights shared by the CPU and Metal decoders.
package spark

import (
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type Weights struct {
	Context, Dim, HeadDim int
	Embedding             gguf.QuantTensor
	Norm                  *nn.RMSNorm
	Output                *nn.QuantLinear
	Layers                []Layer
}

type Layer struct {
	Heads, KVHeads, Window int
	Frequencies            []float64
	PackedQKV              *nn.QuantLinear
	Query, Key, Value      *nn.QuantLinear
	Gate, Output           *nn.QuantLinear
	PackedBias             *tensor.Tensor
	SeparateBias           [3]*tensor.Tensor
	AttentionNorm, FFNNorm *nn.RMSNorm
	FFN                    [3]*nn.QuantLinear
}
