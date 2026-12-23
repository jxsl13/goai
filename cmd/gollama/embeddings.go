package main

import (
	"context"
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type embeddingPooling uint8

const (
	meanPool embeddingPooling = 1
	clsPool  embeddingPooling = 2
	lastPool embeddingPooling = 3
	// rankPool scores a query-document prompt with the model's classifier,
	// as llama.cpp's LLAMA_POOLING_TYPE_RANK.
	rankPool embeddingPooling = 4
)

type embeddingEngine struct {
	encoder     gpu.Encoder
	width       int
	pooling     embeddingPooling
	normalize   int
	batchTokens int
	batchSlots  int
	slot        chan struct{}
	lastOnly    func([][]int) ([][]float32, error)
	classifier  *rankHead // scores rank-pooled states
	jobs        chan embeddingJob
	stop        chan struct{}
	closed      bool // guarded by slot
}

func openEmbeddingModel(raw *gguf.RawFileHandle, options settings) (serve.Config, func(), error) {
	var cfg serve.Config
	meta := raw.Metadata
	arch, _ := meta["general.architecture"].(string)
	size, _ := metadataInt(meta[arch+".context_length"])
	width, _ := metadataInt(meta[arch+".embedding_length"])
	values, _ := meta["tokenizer.ggml.tokens"].([]any)
	cfg.Vocabulary = len(values)
	limit := options.totalContext
	if limit > 0 {
		limit /= max(options.parallel, 1)
		if limit < 2 {
			return cfg, nil, fmt.Errorf("gollama: --ctx-size leaves fewer than two embedding tokens per slot")
		}
		limit = min(limit, size)
	}
	if size < 2 || width < 1 || cfg.Vocabulary == 0 {
		return cfg, nil, fmt.Errorf("gollama: invalid embedding model geometry or context limit")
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
	if value, ok := meta[arch+".pooling_type"]; ok && options.pooling == "" {
		v, valid := metadataInt(value)
		if !valid || v < int(meanPool) || v > int(rankPool) {
			return cfg, nil, fmt.Errorf("gollama: unsupported embedding pooling type %v", value)
		}
		pooling = embeddingPooling(v)
	}
	switch options.pooling {
	case "":
	case "mean":
		pooling = meanPool
	case "cls":
		pooling = clsPool
	case "last":
		pooling = lastPool
	case "rank":
		pooling = rankPool
	default:
		return cfg, nil, fmt.Errorf("gollama: --pooling must be mean, cls, last, or rank")
	}
	var head *rankHead
	if pooling == rankPool {
		var err error
		if head, err = readRankHead(raw, arch, width); err != nil {
			return cfg, nil, err
		}
		cfg.Reranking = &serve.Reranking{}
		if template, ok := meta["tokenizer.chat_template.rerank"].(string); ok {
			cfg.Reranking.Template = template
		} else if err := rerankTokens(meta, values, cfg.Reranking); err != nil {
			return cfg, nil, err
		}
	}
	tokenizer, err := ggufTokenizer(meta)
	if err != nil {
		return cfg, nil, err
	}
	cfg.Tokenizer = tokenizer
	if arch == "bert" {
		start, ok := embeddingToken(meta, values, []string{"cls", "bos"}, "[CLS]")
		if !ok {
			return cfg, nil, fmt.Errorf("gollama: BERT tokenizer is missing its classification token")
		}
		end, ok := embeddingToken(meta, values, []string{"seperator", "separator", "eos"}, "[SEP]")
		if !ok {
			return cfg, nil, fmt.Errorf("gollama: BERT tokenizer is missing its separator token")
		}
		cfg.BOS = &start
		cfg.EmbeddingSuffix = []int{end}
	} else {
		if ggufAddsBOS(meta) {
			start, ok := embeddingToken(meta, values, []string{"bos"}, "<|endoftext|>")
			if !ok {
				return cfg, nil, fmt.Errorf("gollama: embedding tokenizer is missing its BOS token")
			}
			cfg.BOS = &start
		}
		if meta["tokenizer.ggml.add_eos_token"] == true {
			end, ok := embeddingToken(meta, values, []string{"eos"}, "<|endoftext|>")
			if !ok {
				return cfg, nil, fmt.Errorf("gollama: embedding tokenizer is missing its EOS token")
			}
			cfg.EmbeddingSuffix = []int{end}
		}
	}
	var encoder gpu.Encoder
	if options.cpuOnly {
		encoder, err = nlp.NewQuantCPUEncoder(raw, cfg.Context)
	} else {
		encoder, err = gpu.NewMetalEncoderFromGGUF(raw, cfg.Context)
	}
	if err != nil {
		return cfg, nil, err
	}
	normalize := options.normalize
	if value, ok := meta[arch+".embedding_normalize"].(bool); !options.explicitNormalize && ok && !value {
		normalize = -1
	}
	batchTokens := 1024
	if limit := options.explicitTokenBudget(); limit > 0 {
		batchTokens = limit
	}
	engine := &embeddingEngine{
		encoder: encoder, width: width, pooling: pooling, normalize: normalize,
		batchTokens: batchTokens, batchSlots: options.parallel, slot: make(chan struct{}, 1),
		classifier: head,
	}
	if last, ok := encoder.(interface {
		ForwardLastBatch([][]int) ([][]float32, error)
	}); ok && (pooling == lastPool || pooling == rankPool && arch != "bert") {
		engine.lastOnly = last.ForwardLastBatch
	}
	// The causal Metal encoder packs multiple private suffixes into one pass.
	if arch == "qwen3" && !options.cpuOnly && engine.lastOnly != nil && engine.batchSlots != 1 {
		engine.jobs = make(chan embeddingJob)
		engine.stop = make(chan struct{})
		go engine.serveEmbeddingJobs()
	}
	cfg.Embedder = engine
	cfg.Metrics = engine.metrics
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
		n, rows := 1, len(inputs[0])
		for n < len(inputs) && rows+len(inputs[n]) <= e.batchTokens && (e.batchSlots < 1 || n < e.batchSlots) {
			rows += len(inputs[n])
			n++
		}
		hidden, err := e.submitEmbeddingGroup(ctx, inputs[:n], rows)
		if err != nil {
			return nil, err
		}
		if len(hidden) != n {
			return nil, fmt.Errorf("gollama: invalid embedding batch shape")
		}
		for i, states := range hidden {
			rows := len(inputs[i])
			if e.lastOnly != nil {
				rows = 1
			}
			if len(states) != rows*e.width {
				return nil, fmt.Errorf("gollama: invalid embedding output shape")
			}
			out = append(out, e.pool(states))
		}
		inputs = inputs[n:]
	}
	return out, nil
}

func (e *embeddingEngine) metrics() gpu.BatchMetrics {
	return gpu.BatchMetrics{Running: len(e.slot)}
}

func (e *embeddingEngine) close() {
	e.slot <- struct{}{}
	defer func() { <-e.slot }()
	if !e.closed {
		e.closed = true
		if e.stop != nil {
			close(e.stop)
		}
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
		return nil, fmt.Errorf("gollama: embedding encoder is closed")
	}
	if e.lastOnly != nil {
		return e.lastOnly(inputs)
	}
	return e.encoder.ForwardBatch(inputs)
}

func (e *embeddingEngine) pool(states []float32) []float32 {
	if e.pooling == rankPool {
		// Causal models score their last token, encoders the first.
		if e.classifier.last {
			return e.classifier.score(states[len(states)-e.width:])
		}
		return e.classifier.score(states[:e.width])
	}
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
		if e.normalize == -1 {
			scale := float32(e.width) / float32(len(states))
			for i := range out {
				out[i] *= scale
			}
		}
	}
	normalizeEmbedding(out, e.normalize)
	return out
}

func normalizeEmbedding(values []float32, order int) {
	var scale float64
	switch order {
	case -1:
		return
	case 1:
		for _, x := range values {
			scale += math.Abs(float64(x))
		}
	case 2:
		var sum float64
		for _, x := range values {
			sum += float64(x) * float64(x)
		}
		scale = math.Sqrt(sum)
	default:
		var peak float64
		for _, x := range values {
			peak = max(peak, math.Abs(float64(x)))
		}
		if peak == 0 {
			return
		}
		if order == 0 {
			scale = peak / 32760
			break
		}
		// Dividing by the peak avoids overflow for large p-norm orders.
		var sum float64
		for _, x := range values {
			sum += math.Pow(math.Abs(float64(x))/peak, float64(order))
		}
		scale = peak * math.Pow(sum, 1/float64(order))
	}
	if scale > 0 {
		factor := 1 / scale
		for i, value := range values {
			values[i] = float32(float64(value) * factor)
		}
	}
}
