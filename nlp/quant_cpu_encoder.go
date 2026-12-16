package nlp

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// QuantCPUEncoder returns contextual states for independent GGUF input sequences.
// Calls are sequential. The checkpoint must remain open until Release.
type QuantCPUEncoder struct {
	limit   int
	forward func([]int) (*tensor.Tensor, error)
	close   func() error
}

// NewQuantCPUEncoder selects an eager CPU encoder for BERT, causal Qwen3 or
// EmbeddingGemma.
func NewQuantCPUEncoder(raw *gguf.RawFileHandle, limit int) (*QuantCPUEncoder, error) {
	if raw == nil || raw.RawFile == nil {
		return nil, fmt.Errorf("nlp: missing CPU embedding checkpoint")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		return nil, fmt.Errorf("nlp: CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	e := &QuantCPUEncoder{}
	var maxContext int
	switch arch := raw.Metadata["general.architecture"]; arch {
	case "bert":
		model, err := QuantBertFromGGUF(raw)
		if err != nil {
			return nil, err
		}
		maxContext, e.close = model.Config.MaxPos, model.Close
		e.forward = func(tokens []int) (*tensor.Tensor, error) {
			return model.Forward(ctx, tokens, nil)
		}
	case "qwen3":
		if raw.Metadata["qwen3.attention.causal"] == false {
			return nil, fmt.Errorf("nlp: Qwen3 embedding requires causal attention")
		}
		model, err := QuantDenseFromMappedGGUF(raw)
		if err != nil {
			return nil, err
		}
		maxContext, e.close = model.Config.Ctx, model.Close
		e.forward = func(tokens []int) (*tensor.Tensor, error) {
			x, err := model.forwardHidden(ctx, tokens, nil)
			if err != nil {
				return nil, err
			}
			return model.normalize(ctx, model.Norm, x, nil)
		}
	case "gemma-embedding":
		for _, name := range []string{"dense_2.weight", "dense_3.weight"} {
			if _, ok := raw.Tensors[name]; ok {
				return nil, fmt.Errorf("nlp: EmbeddingGemma's sentence-transformers dense layers (%s) are not supported", name)
			}
		}
		model, err := loadQuantGemmaText(raw)
		if err != nil {
			return nil, err
		}
		maxContext, e.close = model.context, model.Close
		e.forward = func(tokens []int) (*tensor.Tensor, error) { return model.encode(ctx, tokens) }
	default:
		return nil, fmt.Errorf("nlp: unsupported CPU embedding architecture %v", arch)
	}
	if limit < 0 || limit > maxContext {
		e.Release()
		return nil, fmt.Errorf("nlp: CPU embedding context %d outside [0,%d]", limit, maxContext)
	}
	if limit == 0 {
		limit = maxContext
	}
	e.limit = limit
	return e, nil
}

// ForwardBatch returns all normalized hidden rows in input order.
func (e *QuantCPUEncoder) ForwardBatch(sequences [][]int) ([][]float32, error) {
	return e.encode(sequences, false)
}

// ForwardLastBatch returns only the final hidden row of each input sequence.
func (e *QuantCPUEncoder) ForwardLastBatch(sequences [][]int) ([][]float32, error) {
	return e.encode(sequences, true)
}

func (e *QuantCPUEncoder) encode(sequences [][]int, lastOnly bool) ([][]float32, error) {
	if e.forward == nil {
		return nil, fmt.Errorf("nlp: CPU embedding encoder is closed")
	}
	out := make([][]float32, len(sequences))
	for i, tokens := range sequences {
		if len(tokens) == 0 || len(tokens) > e.limit {
			return nil, fmt.Errorf("nlp: CPU embedding input length %d outside [1,%d]", len(tokens), e.limit)
		}
		states, err := e.forward(tokens)
		if err != nil {
			return nil, err
		}
		states = states.Cast(tensor.F32).Contiguous()
		if states.Ndim() != 2 || states.Shape()[0] != len(tokens) {
			return nil, fmt.Errorf("nlp: CPU embedding returned hidden shape %v for %d tokens", states.Shape(), len(tokens))
		}
		values := states.Storage().F32()[states.Offset():][:states.Numel()]
		if lastOnly {
			values = slices.Clone(values[len(values)-states.Shape()[1]:])
		}
		out[i] = values
	}
	return out, nil
}

// Release closes this encoder and leaves the caller-owned GGUF handle open.
func (e *QuantCPUEncoder) Release() {
	if e.close != nil {
		_ = e.close()
		e.close, e.forward = nil, nil
	}
}
