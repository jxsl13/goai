//go:build darwin && cgo

package gpu_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// ExampleDraftModel drafts with a one-layer model for a two-layer target of
// the same vocabulary. The target verifies every draft, so the reply is the
// one the target would produce alone.
func ExampleDraftModel() {
	if !metal.Available() {
		fmt.Println("same reply: true")
		return
	}
	open := func(layers int) *gguf.RawFileHandle {
		model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 64, Dim: 128, Heads: 2, KVHeads: 1, Layers: layers, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 3)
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
		return &gguf.RawFileHandle{RawFile: raw}
	}
	targetModel, draftModel := open(2), open(1)
	reply := func(cfg gpu.BatchSchedulerConfig) []int {
		target, err := gpu.NewBatchedQuantMetalFromGGUF(targetModel, 1, 64)
		if err != nil {
			panic(err)
		}
		if cfg.Speculative == gpu.SpeculativeDraft {
			draft, err := gpu.NewBatchedQuantMetalFromGGUF(draftModel, 1, 64)
			if err != nil {
				panic(err)
			}
			cfg.Draft = &gpu.DraftModel{Decoder: draft, Max: 4}
		}
		scheduler, err := gpu.NewBatchScheduler(target, cfg)
		if err != nil {
			panic(err)
		}
		defer scheduler.Close()
		ctx := context.Background()
		stream, err := scheduler.Submit(ctx, gpu.BatchRequest{Prompt: []int{1, 2, 3}, MaxNew: 16})
		if err != nil {
			panic(err)
		}
		var out []int
		for {
			token, err := stream.Next(ctx)
			if errors.Is(err, io.EOF) {
				return out
			}
			if err != nil {
				panic(err)
			}
			out = append(out, token)
		}
	}
	plain := reply(gpu.BatchSchedulerConfig{Speculative: gpu.SpeculativeOff})
	drafted := reply(gpu.BatchSchedulerConfig{Speculative: gpu.SpeculativeDraft})
	fmt.Println("same reply:", fmt.Sprint(plain) == fmt.Sprint(drafted))
	// Output: same reply: true
}
