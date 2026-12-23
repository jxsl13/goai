package nlp_test

import (
	"bytes"
	"fmt"

	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func ExampleQuantCPUEncoder() {
	model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 64, Heads: 1, KVHeads: 1, Layers: 1, Hidden: 128, Eps: 1e-5}, 42)
	if err != nil {
		panic(err)
	}
	meta, weights := nlp.Qwen3ToGGUF(model)
	var data bytes.Buffer
	if err := gguf.Write(&data, &gguf.File{Version: 3, Metadata: meta, Tensors: weights}); err != nil {
		panic(err)
	}
	raw, err := gguf.ReadRaw(&data)
	if err != nil {
		panic(err)
	}
	encoder, err := nlp.NewQuantCPUEncoder(&gguf.RawFileHandle{RawFile: raw}, 16)
	if err != nil {
		panic(err)
	}
	defer encoder.Release()
	inputs := [][]int{{12, 24}, {13, 54, 7}}
	states, err := encoder.ForwardBatch(inputs)
	if err != nil {
		panic(err)
	}
	last, err := encoder.ForwardLastBatch(inputs)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%d sequences, %d first-sequence states, hidden width %d\n", len(states), len(states[0])/len(last[0]), len(last[0]))
	// Output: 2 sequences, 2 first-sequence states, hidden width 64
}
