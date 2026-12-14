package gpu_test

import (
	"fmt"
	"os"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func ExampleModelMemory() {
	model, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 64, Ctx: 128, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 1, Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	types := make(map[string]gguf.QuantType)
	for name, tensor := range tensors {
		if tensor.Ndim() == 2 {
			types[name] = gguf.Q8_0
		}
	}
	file, err := os.CreateTemp("", "goai-memory-*.gguf")
	if err != nil {
		panic(err)
	}
	defer os.Remove(file.Name())
	if err := gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, types); err != nil {
		_ = file.Close()
		panic(err)
	}
	if err := file.Close(); err != nil {
		panic(err)
	}

	raw, err := gguf.OpenRawModel(file.Name())
	if err != nil {
		panic(err)
	}
	defer raw.Close()
	memory, err := gpu.ProfileGGUF(raw)
	if err != nil {
		panic(err)
	}
	fmt.Println(memory.TrainedContext, memory.KVBytes(false))
	fmt.Println(memory.ProjectedMetalBytes(128, 2) > memory.MetalWeights)
	// Output:
	// 128 512
	// true
}

func ExampleDraftMemory() {
	draft := gpu.DraftMemory{FixedScratch: 4096, ScratchPerRow: 256}
	fmt.Println(draft.FixedScratch+4*draft.ScratchPerRow, "bytes")
	// Output:
	// 5120 bytes
}
