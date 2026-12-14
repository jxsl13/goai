// Package nemotronh defines validated checkpoint weights shared by the CPU and device decoders.
package nemotronh

import (
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type Weights struct {
	Context, Dim, HeadDim int
	Embedding             gguf.QuantTensor
	Norm                  *nn.RMSNorm
	Head                  *nn.QuantLinear
	Layers                []Layer
}

type Layer struct {
	Norm      *nn.RMSNorm
	Mixer     *Mixer
	Attention *Attention
	FFN       *FFN
	MoE       *MoE
}

type Mixer struct {
	Heads, HeadWidth, Groups, Taps, StateWidth int
	Epsilon                                    float32
	In, Out                                    *nn.QuantLinear
	Filter, Bias, A, Skip, DeltaBias, Gain     *tensor.Tensor
}

type Attention struct {
	Heads, KVHeads       int
	Packed, Q, K, V, Out *nn.QuantLinear
	PackedBias, OutBias  *tensor.Tensor
	SeparateBias         [3]*tensor.Tensor
}

type FFN struct {
	Up, Down         *nn.QuantLinear
	UpBias, DownBias *tensor.Tensor
}

type MoE struct {
	Router, LatentDown, LatentUp *nn.QuantLinear
	Bias                         []float32
	Shared                       *FFN
	TopK                         int
	Normalize                    bool
	Scale                        float32
}
