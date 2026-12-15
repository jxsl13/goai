package nlp_test

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// ExampleLoRAAdapter writes a rank-1 adapter in llama.cpp's GGUF layout,
// reads it back and merges it into a 2×2 weight.
func ExampleLoRAAdapter() {
	adapter := &nlp.LoRAAdapter{Arch: "llama", Alpha: 2, Pairs: map[string]nlp.LoRAPair{
		"blk.0.attn_q.weight": {
			A: tensor.FromFloat32(tensor.Shape{1, 2}, []float32{1, 0}),   // [rank, in]
			B: tensor.FromFloat32(tensor.Shape{2, 1}, []float32{0.5, 1}), // [out, rank]
		},
	}}
	dir, err := os.MkdirTemp("", "lora")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "adapter.gguf")
	meta, tensors := nlp.LoRAToGGUF(adapter)
	if err := gguf.WriteFile(path, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}); err != nil {
		panic(err)
	}
	read, err := nlp.ReadLoRAGGUF(path)
	if err != nil {
		panic(err)
	}
	weights := map[string]*tensor.Tensor{"blk.0.attn_q.weight": tensor.FromFloat32(tensor.Shape{2, 2}, []float32{1, 0, 0, 1})}
	// W + scale·(alpha/rank)·B·A with scale 1 and alpha/rank 2.
	if err := read.Merge(weights, 1); err != nil {
		panic(err)
	}
	fmt.Println(read.Names(), read.Factor(read.Pairs["blk.0.attn_q.weight"].Rank()))
	fmt.Println(weights["blk.0.attn_q.weight"].Storage().F32())
	// Output:
	// [blk.0.attn_q.weight] 2
	// [2 0 2 1]
}

// ExampleLoRAPair shows the factor shapes: A is [rank, in], B is [out, rank].
func ExampleLoRAPair() {
	pair := nlp.LoRAPair{A: tensor.New(tensor.F32, tensor.Shape{8, 4096}), B: tensor.New(tensor.F32, tensor.Shape{1024, 8})}
	fmt.Println(pair.Rank(), pair.A.Shape(), pair.B.Shape())
	// Output: 8 (8, 4096) (1024, 8)
}
