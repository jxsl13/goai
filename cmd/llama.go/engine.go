package main

import (
	"context"
	"fmt"
	"math"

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

type generationCapacity struct {
	slots, context, poolTokens int
}

func (cfg settings) generationCapacity(arch string, checkpointContext int) (generationCapacity, error) {
	sequences := cfg.parallel
	if sequences < 1 {
		sequences = 1
		if gpu.MetalSupportsBatching(arch) {
			sequences = 4
		}
	}
	shared := cfg.unifiedKV || cfg.kvPoolBytes > 0
	context := cfg.totalContext
	if context > 0 && !shared {
		context /= sequences
		if context < 2 {
			return generationCapacity{}, fmt.Errorf("llama.go: --ctx-size leaves fewer than two tokens per slot")
		}
	}
	if cfg.slotContext > 0 {
		context = cfg.slotContext
	}
	if context == 0 && ((cfg.unifiedKV && cfg.kvPoolBytes == 0) || (arch != "qwen35" && arch != "qwen35moe")) {
		context = 8192
	}
	if checkpointContext > 0 && context > 0 {
		context = min(context, checkpointContext)
	}
	pool := cfg.totalContext
	if cfg.unifiedKV && cfg.kvPoolBytes == 0 {
		if pool == 0 {
			if context > math.MaxInt/sequences {
				return generationCapacity{}, fmt.Errorf("llama.go: shared KV token capacity overflows")
			}
			pool = context * sequences
		}
		if pool < context {
			return generationCapacity{}, fmt.Errorf("llama.go: shared KV pool cannot hold one full slot")
		}
	} else {
		pool = 0
	}
	return generationCapacity{slots: sequences, context: context, poolTokens: pool}, nil
}

func openEngine(raw *gguf.RawFileHandle, cfg settings, checkpointContext int) (metalEngine, error) {
	arch, _ := raw.Metadata["general.architecture"].(string)
	capacity, err := cfg.generationCapacity(arch, checkpointContext)
	if err != nil {
		return metalEngine{}, err
	}
	var dec gpudecode.BatchedLlama
	if capacity.slots > 1 || cfg.speculative == gpu.SpeculativeMTP || cfg.kvPoolBytes > 0 || capacity.poolTokens > 0 {
		dec, err = gpu.NewBatchedMetalFromGGUF(raw, capacity.slots, capacity.context,
			gpu.WithMetalKVPoolBytes(cfg.kvPoolBytes), gpu.WithMetalKVPoolTokens(capacity.poolTokens))
	} else {
		dec, err = gpu.NewSingleMetalBatchDecoder(raw, capacity.context)
	}
	if err != nil {
		return metalEngine{}, err
	}
	scheduler, err := gpu.NewBatchScheduler(dec, gpu.BatchSchedulerConfig{
		TokenBudget: cfg.tokenBudget(), ReusePrompt: cfg.cachePrompt, Speculative: cfg.speculative,
	})
	if err != nil {
		dec.Close()
		return metalEngine{}, err
	}
	return metalEngine{scheduler: scheduler, context: dec.Ctx()}, nil
}
