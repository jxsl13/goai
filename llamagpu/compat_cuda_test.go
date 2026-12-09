//go:build cuda && cgo && (linux || windows)

package llamagpu_test

import (
	"fmt"
	"github.com/jxsl13/goai/backend/cuda"
	"github.com/jxsl13/goai/llamagpu"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// Legacy callers may still require the concrete CUDA buffer at compile time.
var _ func(*llamagpu.BatchedDecoderF16, []*llamagpu.BatchedSeq, []int32) (*cuda.DeviceF32, error) = (*llamagpu.BatchedDecoderF16).Logits

func ExampleBatchedDecoderF16_Logits() {
	if !cuda.Available() {
		fmt.Println("one token per active sequence")
		return
	}
	m, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 128, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 7)
	if err != nil {
		panic(err)
	}
	d, err := llamagpu.NewBatchedDecoderF16(m, 1, 16)
	if err != nil {
		panic(err)
	}
	defer d.Close()
	seq := d.NewSequence()
	defer seq.Release()
	active := []*gpu.BatchedSeq{seq}
	logits, err := d.Logits(active, []int32{1})
	if err != nil {
		panic(err)
	}
	defer logits.Free()
	ids, err := d.Decode(active, []int32{2})
	if err != nil || len(ids) != 1 || seq.Len() != 2 {
		panic("batch step failed")
	}
	fmt.Println("one token per active sequence")
	// Output: one token per active sequence
}
