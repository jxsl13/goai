package gpudecode

import (
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// QuantizedLlamaBlockWeights holds packed [output, input] projections and dense norm gains.
type QuantizedLlamaBlockWeights struct {
	// AttnNorm and FFNNorm are RMSNorm gains before attention and the feed-forward layer.
	AttnNorm, FFNNorm *tensor.Tensor
	// Wq, Wk, Wv, and Wo project queries, keys, values, and attention output.
	Wq, Wk, Wv, Wo gguf.QuantTensor
	// Gate, Up, and Down are the three SwiGLU projections.
	Gate, Up, Down gguf.QuantTensor
	// InterleavedRotary denotes adjacent pairs in the encoded query and key rows.
	InterleavedRotary bool
}

// QuantizedLlamaWeights holds the weights and geometry for batched decode.
type QuantizedLlamaWeights struct {
	// Vocab is the number of token IDs.
	Vocab int
	// Dim is the embedding and residual width.
	Dim int
	// Heads is the number of query heads.
	Heads int
	// KVHeads is the number of key/value heads. Zero uses Heads.
	KVHeads int
	// Eps is the epsilon for RMS normalization.
	Eps float64
	// RopeBase is the base frequency parameter for rotary position embeddings.
	RopeBase float64
	// GatherEmbedding fills one float32 row in dst for each token.
	GatherEmbedding func(tokens []int32, dst []float32) error
	// Norm is the final RMS normalization gain.
	Norm *tensor.Tensor
	// Out projects the normalized residual to logits.
	Out gguf.QuantTensor
	// Blocks are the decoder blocks in forward order.
	Blocks []QuantizedLlamaBlockWeights
}

// BatchedQuantizedLlamaProvider constructs a paged decoder without requantizing
// the checkpoint projections.
type BatchedQuantizedLlamaProvider interface {
	// NewBatchedQuantizedLlama uploads weights and allocates the specified KV capacity.
	NewBatchedQuantizedLlama(weights QuantizedLlamaWeights, maxSequences, maxContext int, int8KV bool) (BatchedLlama, error)
}
