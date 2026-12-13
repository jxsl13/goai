package main

import (
	"context"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type metalEngine struct {
	scheduler *gpu.BatchScheduler
	context   int
}

func (e metalEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	return e.scheduler.Submit(ctx, req)
}

func openEngine(raw *gguf.RawFileHandle, ctx, sequences, checkpointContext int, kvPoolBytes int64, speculative gpu.SpeculativeMode) (metalEngine, error) {
	arch, _ := raw.Metadata["general.architecture"].(string)
	batched := arch == "llama" || arch == "qwen35" || arch == "qwen35moe"
	if sequences == 0 {
		sequences = 1
		if batched {
			sequences = 4
		}
	}
	if ctx == 0 && arch != "qwen35" && arch != "qwen35moe" {
		ctx = 8192
		if checkpointContext > 0 {
			ctx = min(ctx, checkpointContext)
		}
	}
	var dec gpudecode.BatchedLlama
	if sequences > 1 || speculative == gpu.SpeculativeMTP || kvPoolBytes > 0 {
		var err error
		dec, err = gpu.NewBatchedMetalFromGGUF(raw, sequences, ctx, gpu.WithMetalKVPoolBytes(kvPoolBytes))
		if err != nil {
			return metalEngine{}, err
		}
	} else {
		one, err := gpu.NewSingleMetalBatchDecoder(raw, ctx)
		if err != nil {
			return metalEngine{}, err
		}
		dec = one
	}
	limit := dec.Ctx()
	scheduler, err := gpu.NewBatchScheduler(dec, gpu.BatchSchedulerConfig{ReusePrompt: true, Speculative: speculative})
	if err != nil {
		dec.Close()
		return metalEngine{}, err
	}
	return metalEngine{scheduler: scheduler, context: limit}, nil
}
