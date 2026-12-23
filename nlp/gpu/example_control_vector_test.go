//go:build darwin && cgo

package gpu_test

import (
	"bytes"
	"fmt"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// ExampleWithMetalControlVector steers a batched decoder with a control
// vector on its second layer, as llama-server's --control-vector does.
func ExampleWithMetalControlVector() {
	if !metal.Available() {
		fmt.Println("steered decoder ready")
		return
	}
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 32, Dim: 128, Heads: 2, KVHeads: 1, Layers: 2, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 1)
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
	// Real control vectors come from nlp.ReadControlVectorGGUF.
	direction := make([]float32, 128)
	direction[0] = 0.5
	steer := nlp.ControlVector{Directions: [][]float32{nil, direction}}
	dec, err := gpu.NewBatchedQuantMetalFromGGUF(&gguf.RawFileHandle{RawFile: raw}, 1, 16, gpu.WithMetalControlVector(steer.Directions))
	if err != nil {
		panic(err)
	}
	defer dec.Close()
	fmt.Println("steered decoder ready")
	// Output: steered decoder ready
}
