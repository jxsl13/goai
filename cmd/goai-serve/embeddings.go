package main

import (
	"context"
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type embeddingPooling uint8

const (
	meanPool embeddingPooling = 1
	clsPool  embeddingPooling = 2
	lastPool embeddingPooling = 3
)

type embeddingEngine struct {
	encoder   gpu.Encoder
	width     int
	pooling   embeddingPooling
	normalize bool
	slot      chan struct{}
	lastOnly  func([][]int) ([][]float32, error)
	closed    bool // guarded by slot
}

func openEmbeddingModel(raw *gguf.RawFileHandle, limit int) (serve.Config, func(), error) {
	var cfg serve.Config
	meta := raw.Metadata
	arch, _ := meta["general.architecture"].(string)
	size, _ := metadataInt(meta[arch+".context_length"])
	width, _ := metadataInt(meta[arch+".embedding_length"])
	values, _ := meta["tokenizer.ggml.tokens"].([]any)
	cfg.Vocabulary = len(values)
	if size < 2 || width < 1 || cfg.Vocabulary == 0 || limit > size {
		return cfg, nil, fmt.Errorf("goai-serve: invalid embedding model geometry or context limit")
	}
	cfg.Context = size
	if arch == "qwen3" {
		cfg.Context = min(size, 8192)
	}
	if limit > 0 {
		cfg.Context = limit
	}
	pooling := clsPool
	if arch == "qwen3" {
		pooling = lastPool
	}
	if value, ok := meta[arch+".pooling_type"]; ok {
		v, valid := metadataInt(value)
		if !valid || v < int(meanPool) || v > int(lastPool) {
			return cfg, nil, fmt.Errorf("goai-serve: unsupported embedding pooling type %v", value)
		}
		pooling = embeddingPooling(v)
	}
	tokenizer, err := ggufTokenizer(meta)
	if err != nil {
		return cfg, nil, err
	}
	cfg.Tokenizer = tokenizer
	if arch == "bert" {
		start, ok := embeddingToken(meta, values, []string{"cls", "bos"}, "[CLS]")
		if !ok {
			return cfg, nil, fmt.Errorf("goai-serve: BERT tokenizer is missing its classification token")
		}
		end, ok := embeddingToken(meta, values, []string{"seperator", "separator", "eos"}, "[SEP]")
		if !ok {
			return cfg, nil, fmt.Errorf("goai-serve: BERT tokenizer is missing its separator token")
		}
		cfg.BOS = &start
		cfg.EmbeddingSuffix = []int{end}
	} else {
		if meta["tokenizer.ggml.add_bos_token"] == true {
			start, ok := embeddingToken(meta, values, []string{"bos"}, "<|endoftext|>")
			if !ok {
				return cfg, nil, fmt.Errorf("goai-serve: embedding tokenizer is missing its BOS token")
			}
			cfg.BOS = &start
		}
		if meta["tokenizer.ggml.add_eos_token"] == true {
			end, ok := embeddingToken(meta, values, []string{"eos"}, "<|endoftext|>")
			if !ok {
				return cfg, nil, fmt.Errorf("goai-serve: embedding tokenizer is missing its EOS token")
			}
			cfg.EmbeddingSuffix = []int{end}
		}
	}
	encoder, err := gpu.NewMetalEncoderFromGGUF(raw, cfg.Context)
	if err != nil {
		return cfg, nil, err
	}
	normalize := true
	if value, ok := meta[arch+".embedding_normalize"].(bool); ok {
		normalize = value
	}
	engine := &embeddingEngine{encoder: encoder, width: width, pooling: pooling, normalize: normalize, slot: make(chan struct{}, 1)}
	if last, ok := encoder.(interface {
		ForwardLastBatch([][]int) ([][]float32, error)
	}); ok && pooling == lastPool {
		engine.lastOnly = last.ForwardLastBatch
	}
	cfg.Embedder = engine
	return cfg, engine.close, nil
}

func embeddingToken(meta map[string]any, vocab []any, names []string, marker string) (int, bool) {
	for _, name := range names {
		if id, ok := metadataInt(meta["tokenizer.ggml."+name+"_token_id"]); ok && id < len(vocab) {
			return id, true
		}
	}
	for i, value := range vocab {
		if value == marker {
			return i, true
		}
	}
	return 0, false
}

func (e *embeddingEngine) Embed(ctx context.Context, inputs [][]int) ([][]float32, error) {
	out := make([][]float32, 0, len(inputs))
	for len(inputs) > 0 {
		const batchTokens = 1024
		n, rows := 1, len(inputs[0])
		for n < len(inputs) && rows+len(inputs[n]) <= batchTokens {
			rows += len(inputs[n])
			n++
		}
		hidden, err := e.forward(ctx, inputs[:n])
		if err != nil {
			return nil, err
		}
		if len(hidden) != n {
			return nil, fmt.Errorf("goai-serve: invalid embedding batch shape")
		}
		for i, states := range hidden {
			rows := len(inputs[i])
			if e.lastOnly != nil {
				rows = 1
			}
			if len(states) != rows*e.width {
				return nil, fmt.Errorf("goai-serve: invalid embedding output shape")
			}
			out = append(out, e.pool(states))
		}
		inputs = inputs[n:]
	}
	return out, nil
}

func (e *embeddingEngine) close() {
	e.slot <- struct{}{}
	defer func() { <-e.slot }()
	if !e.closed {
		e.closed = true
		e.encoder.Release()
	}
}

func (e *embeddingEngine) forward(ctx context.Context, inputs [][]int) ([][]float32, error) {
	select {
	case e.slot <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	defer func() { <-e.slot }()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if e.closed {
		return nil, fmt.Errorf("goai-serve: embedding encoder is closed")
	}
	if e.lastOnly != nil {
		return e.lastOnly(inputs)
	}
	return e.encoder.ForwardBatch(inputs)
}

func (e *embeddingEngine) pool(states []float32) []float32 {
	out := make([]float32, e.width)
	switch e.pooling {
	case clsPool:
		copy(out, states)
	case lastPool:
		copy(out, states[len(states)-e.width:])
	case meanPool:
		for row := range len(states) / e.width {
			for i, x := range states[row*e.width:][:e.width] {
				out[i] += x
			}
		}
		if !e.normalize {
			scale := float32(e.width) / float32(len(states))
			for i := range out {
				out[i] *= scale
			}
		}
	}
	if e.normalize {
		var sum float64
		for _, x := range out {
			sum += float64(x) * float64(x)
		}
		if sum > 0 {
			factor := float32(1 / math.Sqrt(sum))
			for i := range out {
				out[i] *= factor
			}
		}
	}
	return out
}
