package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// CUDABatchOption configures a quantized CUDA batched decoder.
type CUDABatchOption func(*cudaBatchConfig)

type cudaBatchConfig struct {
	int8KV bool
}

// WithCUDAInt8KV uses an int8 paged KV cache in place of the default F32 cache.
func WithCUDAInt8KV() CUDABatchOption {
	return func(cfg *cudaBatchConfig) { cfg.int8KV = true }
}

func newBatchedLlamaCUDAFromGGUF(raw *gguf.RawFileHandle, maxSeqs, maxLen int, opts ...CUDABatchOption) (gpudecode.BatchedLlama, error) {
	if maxSeqs < 1 || maxLen < 1 {
		return nil, fmt.Errorf("nlp/gpu(cuda batched): sequence and context limits must be positive")
	}
	device, _ := backend.Get(backend.CUDA)
	provider, ok := device.(gpudecode.BatchedQuantizedLlamaProvider)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: CUDA batched quantized decoder unavailable")
	}
	model, err := nlp.QuantDenseFromMappedGGUF(raw)
	if err != nil {
		return nil, err
	}
	defer model.Close()
	weights, err := cudaQuantBatchedWeights(model)
	if err != nil {
		return nil, err
	}
	if maxLen > model.Config.Ctx {
		return nil, fmt.Errorf("nlp/gpu(cuda batched): context %d exceeds checkpoint limit %d", maxLen, model.Config.Ctx)
	}
	config := cudaBatchConfig{}
	for _, opt := range opts {
		opt(&config)
	}
	return provider.NewBatchedQuantizedLlama(weights, maxSeqs, maxLen, config.int8KV)
}

func cudaQuantBatchedWeights(m *nlp.QuantLlama) (gpudecode.QuantizedLlamaWeights, error) {
	embed, mapped := m.MappedEmbedding()
	var gather func([]int32, []float32) error
	if mapped {
		if err := embed.GatherRowsF32(nil, nil); err != nil {
			return gpudecode.QuantizedLlamaWeights{}, err
		}
		gather = func(tokens []int32, dst []float32) error {
			var small [64]int
			rows := small[:0]
			for _, token := range tokens {
				rows = append(rows, int(token))
			}
			return embed.GatherRowsF32(dst, rows)
		}
	} else {
		width := m.Config.Dim
		data := m.TokEmb.Cast(tensor.F32).Contiguous().Storage().F32()
		gather = func(tokens []int32, dst []float32) error {
			for i, token := range tokens {
				start := int(token) * width
				copy(dst[i*width:][:width], data[start:][:width])
			}
			return nil
		}
	}

	projection := func(w *nn.QuantLinear) gguf.QuantTensor {
		return gguf.QuantTensor{Data: w.Weight, Shape: tensor.Shape{w.Out, w.In}, GGType: uint32(w.QT)}
	}
	cfg := m.Config
	blocks := make([]gpudecode.QuantizedLlamaBlockWeights, len(m.Blocks))
	for i, b := range m.Blocks {
		if b.Bq != nil || b.Bk != nil || b.Bv != nil || b.QNorm != nil || b.KNorm != nil {
			return gpudecode.QuantizedLlamaWeights{}, fmt.Errorf("nlp/gpu(cuda batched): unsupported attention in layer %d", i)
		}
		blocks[i] = gpudecode.QuantizedLlamaBlockWeights{
			AttnNorm: b.AttnNorm.Gamma, FFNNorm: b.FFNNorm.Gamma,
			Wq: projection(b.Wq), Wk: projection(b.Wk), Wv: projection(b.Wv), Wo: projection(b.Wo),
			Gate: projection(b.FFN.Gate), Up: projection(b.FFN.Up), Down: projection(b.FFN.Down),
			InterleavedRotary: b.RotaryInterleaved,
		}
	}
	return gpudecode.QuantizedLlamaWeights{
		Vocab: cfg.Vocab, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: cfg.KVHeads,
		Eps: cfg.Eps, RopeBase: cfg.RopeBase, Norm: m.Norm.Gamma,
		GatherEmbedding: gather, Out: projection(m.Out), Blocks: blocks,
	}, nil
}
