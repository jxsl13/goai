package main

import (
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

type cpuTestModel struct {
	started chan generation.Config
	closed  chan struct{}
}

func (m cpuTestModel) Generate(prompt []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	cfg := generation.Resolve(opts)
	m.started <- cfg
	out := slices.Clone(prompt)
	for range maxNew {
		token := sampler.SampleWithHistory([]float64{2, 1, 0}, out)
		out = append(out, token)
		if cfg.Stop(token, sampler) {
			break
		}
	}
	return out, nil
}

func (m cpuTestModel) Close() error {
	close(m.closed)
	return nil
}

func TestCPUGenerationStreaming(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	model := cpuTestModel{started: make(chan generation.Config, 1), closed: make(chan struct{})}
	engine := &cpuEngine{model: model, slots: make(chan struct{}, 1), ctx: ctx, cancel: cancel}
	t.Cleanup(engine.close)
	stream, err := engine.Submit(t.Context(), gpu.BatchRequest{
		Prompt: []int{2}, MaxNew: 5, LogitBias: map[int]float32{1: 5},
		Options: []nlp.GenerateOption{nlp.WithEOS(1)}, DisableSpeculation: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if cfg := <-model.started; !cfg.DisableSpeculation {
		t.Fatal("CPU generation ignored the speculative decode opt-out")
	}
	if token, err := stream.Next(t.Context()); err != nil || token != 1 {
		t.Fatalf("next token = %d, err = %v", token, err)
	}
	if _, err := stream.Next(t.Context()); !errors.Is(err, io.EOF) {
		t.Fatalf("expected the stop token to finish generation, got %v", err)
	}
	engine.close()
	<-model.closed
	if _, err := engine.Submit(t.Context(), gpu.BatchRequest{Prompt: []int{2}, MaxNew: 1}); err == nil {
		t.Fatal("closed CPU generation engine admitted a request")
	}
}

func TestCPUGenerationCancelWhileQueued(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	model := cpuTestModel{started: make(chan generation.Config, 2), closed: make(chan struct{})}
	engine := &cpuEngine{model: model, slots: make(chan struct{}, 1), ctx: ctx, cancel: cancel}
	t.Cleanup(engine.close)
	firstContext, stopFirst := context.WithCancel(t.Context())
	t.Cleanup(stopFirst)
	if _, err := engine.Submit(firstContext, gpu.BatchRequest{Prompt: []int{2}, MaxNew: 8}); err != nil {
		t.Fatal(err)
	}
	<-model.started
	pending, stopPending := context.WithCancel(t.Context())
	t.Cleanup(stopPending)
	stream, err := engine.Submit(pending, gpu.BatchRequest{Prompt: []int{1}, MaxNew: 1})
	if err != nil {
		t.Fatal(err)
	}
	stopPending()
	if _, err := stream.Next(t.Context()); !errors.Is(err, context.Canceled) {
		t.Fatalf("pending generation returned %v", err)
	}
	stopFirst()
	engine.close()
	if len(model.started) != 0 {
		t.Fatal("the canceled queued request ran model generation")
	}
}
