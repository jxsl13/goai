package gpudecode

import "github.com/jxsl13/goai/tensor"

// LlamaWeights describes the dense Llama weights consumed by the specialized decode engines.
// Projection matrices are in [input, output] order. The provider uploads them at construction.
type LlamaWeights struct {
	// Vocab is the number of token IDs.
	Vocab int
	// Ctx is the model's context length in tokens.
	Ctx int
	// Dim is the embedding and residual width.
	Dim int
	// Heads is the number of query heads and must divide Dim. Each head has width Dim/Heads.
	Heads int
	// KVHeads is the number of key/value heads shared by the query heads. Zero uses Heads.
	KVHeads int
	// Hidden is the intermediate feed-forward width.
	Hidden int
	// Eps is the epsilon added to the mean square in RMS normalization.
	Eps float64
	// RopeBase is the base frequency parameter for rotary position embeddings.
	RopeBase float64
	// TokEmb maps token IDs to embeddings and has shape [Vocab, Dim].
	TokEmb *tensor.Tensor
	// Norm contains the final RMS normalization gains of shape [Dim].
	Norm *tensor.Tensor
	// Out projects the normalized residual to logits and has shape [Dim, Vocab].
	Out *tensor.Tensor
	// Blocks lists the decoder blocks in forward execution order.
	Blocks []LlamaBlockWeights
}

// LlamaBlockWeights contains RMSNorm gains and attention and SwiGLU projection matrices.
type LlamaBlockWeights struct {
	// AttnNorm contains the RMS gains applied before self-attention, of shape [Dim].
	AttnNorm *tensor.Tensor
	// FFNNorm contains the RMS gains applied before the feed-forward layer, of shape [Dim].
	FFNNorm *tensor.Tensor
	// Wq projects queries and has shape [Dim, Dim].
	Wq *tensor.Tensor
	// Wk projects keys and has shape [Dim, KVHeads*(Dim/Heads)].
	Wk *tensor.Tensor
	// Wv projects values and has the same shape as Wk.
	Wv *tensor.Tensor
	// Wo projects the attention output into the residual stream and has shape [Dim, Dim].
	Wo *tensor.Tensor
	// Gate generates the SwiGLU gate and has shape [Dim, Hidden].
	Gate *tensor.Tensor
	// Up projects to the SwiGLU value branch and has shape [Dim, Hidden].
	Up *tensor.Tensor
	// Down projects the gated activations back to the residual width and has shape [Hidden, Dim].
	Down *tensor.Tensor
}

// GraphLogits is the decoder-owned output of the most recently replayed graph.
// Download values that must survive another replay or release of the graph.
type GraphLogits interface {
	Argmax() int
	TopK(k int) ([]int32, []float32, error)
	// SoftmaxStatsN returns the largest of the first n logits and the sum of exp((logit-max)/temperature).
	SoftmaxStatsN(n int, temperature float64) (maxLogit, sumExp float64, err error)
	DownloadF32(dst []float32) error
}

// LlamaGraph implements the device operations used by graph-based generation.
type LlamaGraph interface {
	Prefill(tokens []int) ([]float32, error)
	Capture() error
	Launch(token, pos int) error
	Step(token, pos int) ([]float32, error)
	DeviceLogits() GraphLogits
	Release()
}

// LlamaGraphProvider constructs a graph decoder with Q4_K projection weights.
type LlamaGraphProvider interface {
	NewQ4KLlamaGraph(weights LlamaWeights, maxLen int, f16KV bool) (LlamaGraph, error)
}

// BatchSequence owns the per-layer KV state of one active sequence.
type BatchSequence interface {
	Len() int
	Release()
}

// BatchedSeq is the opaque handle for one sequence. Value copies share the same state.
type BatchedSeq struct{ state BatchSequence }

// NewBatchedSeq wraps a backend's KV state.
func NewBatchedSeq(state BatchSequence) *BatchedSeq { return &BatchedSeq{state: state} }

// Len returns the token count in the paged cache.
func (s *BatchedSeq) Len() int { return s.state.Len() }

// Release returns the sequence's pages to the backend.
func (s *BatchedSeq) Release() {
	if s != nil && s.state != nil {
		s.state.Release()
	}
}

// SequenceState gives a provider access to its implementation. A zero or nil handle has no state.
func SequenceState(s *BatchedSeq) BatchSequence {
	if s == nil {
		return nil
	}
	return s.state
}

// BatchLogits is a caller-owned [batch, vocab] float32 result.
// Free it after downloading the values or converting them to a host tensor.
type BatchLogits interface {
	Rows() int
	Cols() int
	DownloadF32(dst []float32) error
	ToHost() (*tensor.Tensor, error)
	Free()
}

// BatchedLlama consumes one token per active sequence in a single forward pass.
// Each sequence in a call belongs to this decoder and appears once, paired with its input token.
// Logits and Decode advance the KV state. Release each sequence before closing the decoder.
type BatchedLlama interface {
	NewSequence() *BatchedSeq
	Logits(active []*BatchedSeq, tokens []int32) (BatchLogits, error)
	Decode(active []*BatchedSeq, tokens []int32) ([]int32, error)
	Close()
}

// BatchedLlamaProvider constructs an F16 decoder with paged KV state.
type BatchedLlamaProvider interface {
	NewBatchedLlamaF16(weights LlamaWeights, maxSeqs, maxLen int) (BatchedLlama, error)
}
