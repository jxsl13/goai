package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"sync"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type cpuEngine struct {
	disableSpeculation bool
	model              nlp.QuantModel
	slots              chan struct{}
	ctx                context.Context
	cancel             context.CancelFunc
	mu                 sync.Mutex
	active             sync.WaitGroup
	closeOnce          sync.Once
}

func openCPUEngine(raw *gguf.RawFileHandle, cfg settings, checkpointContext int) (*cpuEngine, int, error) {
	slots := max(cfg.parallel, 1)
	limit := cfg.totalContext / slots
	if cfg.totalContext > 0 && limit < 2 {
		return nil, 0, fmt.Errorf("gollama: --ctx-size leaves fewer than two tokens per slot")
	}
	if limit == 0 {
		limit = 8192
	}
	if checkpointContext > 0 {
		limit = min(limit, checkpointContext)
	}
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, 0, err
	}
	if dense, ok := model.(*nlp.QuantLlama); ok {
		// Phi-3 chooses its LongRoPE factors from the allocated context.
		limit = min(limit, dense.Config.Ctx)
		dense.Config.Ctx = limit
	}
	ctx, cancel := context.WithCancel(context.Background())
	return &cpuEngine{model: model, slots: make(chan struct{}, slots), ctx: ctx, cancel: cancel,
		disableSpeculation: cfg.speculative == gpu.SpeculativeOff}, limit, nil
}

func (e *cpuEngine) close() {
	e.closeOnce.Do(func() {
		e.mu.Lock()
		e.cancel()
		e.mu.Unlock()
		e.active.Wait()
		_ = e.model.Close()
	})
}

func (e *cpuEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(req.Prompt) == 0 || req.MaxNew < 1 {
		return nil, errors.New("gollama: CPU generation requires a prompt and a positive output budget")
	}
	if req.Logprobs != nil {
		return nil, errors.New("gollama: CPU generation does not support logprobs")
	}
	e.mu.Lock()
	if e.ctx.Err() != nil {
		e.mu.Unlock()
		return nil, errors.New("gollama: CPU generation engine is closed")
	}
	e.active.Add(1)
	e.mu.Unlock()
	req.Prompt = slices.Clone(req.Prompt)
	req.Options = slices.Clone(req.Options)
	req.LogitBias = maps.Clone(req.LogitBias)
	stream := &cpuStream{tokens: make(chan int, 1)}
	go e.generate(ctx, req, stream)
	return stream, nil
}

func (e *cpuEngine) generate(ctx context.Context, req gpu.BatchRequest, stream *cpuStream) {
	defer e.active.Done()
	defer close(stream.tokens)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(e.ctx, cancel)
	defer stop()
	select {
	case e.slots <- struct{}{}:
		defer func() { <-e.slots }()
	case <-ctx.Done():
		stream.err = ctx.Err()
		return
	}
	if err := ctx.Err(); err != nil {
		stream.err = err
		return
	}
	observer := generation.Resolve(req.Options).TokenCallback
	if e.disableSpeculation || req.DisableSpeculation {
		req.Options = append(req.Options, func(c *generation.Config) { c.DisableSpeculation = true })
	}
	req.Options = append(req.Options, nlp.WithTokenCallback(func(token int) bool {
		select {
		case stream.tokens <- token:
			return observer != nil && observer(token)
		case <-ctx.Done():
			return true
		}
	}))
	sampler := req.Sampler
	if sampler == nil {
		sampler = nlp.Greedy()
	}
	if len(req.LogitBias) != 0 {
		sampler = cpuBiasedSampler{TokenSampler: sampler, biases: req.LogitBias}
	}
	_, stream.err = e.model.Generate(req.Prompt, req.MaxNew, sampler, req.Options...)
	if stream.err == nil {
		stream.err = ctx.Err()
	}
}

type cpuStream struct {
	tokens chan int
	err    error // published by closing tokens
}

func (s *cpuStream) Next(ctx context.Context) (int, error) {
	select {
	case token, ok := <-s.tokens:
		if ok {
			return token, nil
		}
		if s.err != nil {
			return 0, s.err
		}
		return 0, io.EOF
	case <-ctx.Done():
		return 0, ctx.Err()
	}
}

type cpuBiasedSampler struct {
	nlp.TokenSampler
	biases map[int]float32
}

func (s cpuBiasedSampler) Sample(logits []float64) int {
	return s.SampleWithHistory(logits, nil)
}

func (s cpuBiasedSampler) SampleWithHistory(logits []float64, history []int) int {
	for id, bias := range s.biases {
		if id >= 0 && id < len(logits) {
			logits[id] += float64(bias)
		}
	}
	return s.TokenSampler.SampleWithHistory(logits, history)
}

func (s cpuBiasedSampler) StopTokens() []int {
	if stopper, ok := s.TokenSampler.(interface{ StopTokens() []int }); ok {
		return stopper.StopTokens()
	}
	return nil
}
