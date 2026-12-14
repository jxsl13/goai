package gpu

import (
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestDenseProfileContextFit(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{
		Metadata: map[string]any{"general.architecture": "qwen3"},
		Tensors: map[string]gguf.QuantTensor{
			"token_embd.weight": {Shape: tensor.Shape{64, 256}, Data: make([]byte, 1024)},
			"output.weight":     {Shape: tensor.Shape{64, 256}, Data: make([]byte, 2048)},
		},
	}}
	model := &nlp.QuantLlama{
		Config: nlp.LlamaConfig{Dim: 256, Heads: 4, KVHeads: 2, Hidden: 512, Ctx: 4096, Vocab: 64},
		Blocks: []*nlp.QuantBlock{
			{Wq: &nn.QuantLinear{Out: 512}}, {Wq: &nn.QuantLinear{Out: 512}},
		},
	}
	memory, err := denseMemoryProfile(raw, model)
	if err != nil {
		t.Fatal(err)
	}
	const kvPerToken = 2 * 2 * 128 * 2 * 2
	if memory.KVBytes(false) != kvPerToken || memory.KVBytes(true) != 0 || memory.StatePerStream != 0 ||
		memory.Weights != 3072 || memory.MetalWeights != 2048 || memory.ScratchPerRow <= 0 {
		t.Fatalf("unexpected dense profile %+v", memory)
	}
	const slots, requested = 4, 2048
	budget := memory.Weights + decoderMemoryReserve + kvPerToken*requested*slots
	if got, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget, true, 0); err != nil || got != requested {
		t.Fatalf("exact contiguous budget: got %d,%v", got, err)
	}
	if _, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget-1, true, 0); err == nil ||
		!strings.Contains(err.Error(), "largest context that fits is 2047") {
		t.Fatalf("one-byte short contiguous budget: %v", err)
	}
	pool := int64(kvPerToken * requested)
	budget = memory.Weights + decoderMemoryReserve + pool
	if got, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget, true, pool); err != nil || got != requested {
		t.Fatalf("shared pool charged per stream: got %d,%v", got, err)
	}
	if _, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget-1, true, pool); err == nil {
		t.Fatal("accepted a shared pool exceeding the budget")
	}
}
