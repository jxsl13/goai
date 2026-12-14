// Package gemmatext describes quantized Gemma text weights shared by decoders.
package gemmatext

import (
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
)

// DenseModel is a borrowed view of the loaded projections and attention geometry.
type DenseModel struct {
	Dim, Context int
	Epsilon      float32
	LogitCap     float64
	Embedding    gguf.QuantTensor
	Output       *nn.QuantLinear
	FinalNorm    []float32
	Layers       []DenseLayer
}

// DenseLayer describes one pre/post-normalized attention and GeGLU block.
type DenseLayer struct {
	Heads, KVHeads, HeadWidth, Window    int
	AttentionScale                       float64
	Frequencies                          []float64
	Query, Key, Value, AttentionOutput   *nn.QuantLinear
	Gate, Up, Down                       *nn.QuantLinear
	AttentionNorm, QueryNorm, KeyNorm    []float32
	PostAttentionNorm, FFNNorm, PostNorm []float32
	ResidualScale                        float32
}
