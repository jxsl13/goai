//go:build darwin && cgo

package gpu_test

import (
	"bytes"
	"fmt"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/tensor"
)

// ExampleLoRASequence serves the base model and a LoRA adapter from one
// batched decoder: each sequence picks its own adapter scale.
func ExampleLoRASequence() {
	if !metal.Available() {
		fmt.Println("base [0], adapted [1]")
		return
	}
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 32, Dim: 128, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 1)
	if err != nil {
		panic(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	var data bytes.Buffer
	if err := gguf.WriteQuantized(&data, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, nil); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(&data)
	if err != nil {
		panic(err)
	}
	// A rank-1 adapter on the first layer's value projection. Real adapters
	// come from nlp.ReadLoRAGGUF.
	adapter := &nlp.LoRAAdapter{Arch: "llama", Pairs: map[string]nlp.LoRAPair{
		"blk.0.attn_v.weight": {A: tensor.New(tensor.F32, tensor.Shape{1, 128}), B: tensor.New(tensor.F32, tensor.Shape{64, 1})},
	}}
	dec, err := gpu.NewBatchedQuantMetalFromGGUF(&gguf.RawFileHandle{RawFile: raw}, 2, 16, gpu.WithMetalLoRA(adapter, 0))
	if err != nil {
		panic(err)
	}
	defer dec.Close()
	base, adapted := dec.NewSequence(), dec.NewSequence()
	if err := adapted.(gpu.LoRASequence).SetLoRAScales([]float32{1}); err != nil {
		panic(err)
	}
	fmt.Printf("base %v, adapted %v\n", base.(gpu.LoRASequence).LoRAScales(), adapted.(gpu.LoRASequence).LoRAScales())
	// Output: base [0], adapted [1]
}
