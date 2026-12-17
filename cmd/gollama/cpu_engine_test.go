package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/tensor"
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

func TestCPUPhi3SlotSelectsRotaryProfile(t *testing.T) {
	const trained, original = 64, 16
	m, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 12, Ctx: trained, Dim: 32, Heads: 4, KVHeads: 2, Layers: 1, Hidden: 32, Eps: 1e-5, RopeBase: 10000}, 11)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.Phi3ToGGUF(m)
	meta["phi3.rope.scaling.original_context_length"] = uint32(original)
	short, long := []float32{1, 1, 1, 1}, []float32{2, 3, 4, 5}
	tensors["rope_factors_short.weight"] = tensor.FromFloat32(tensor.Shape{4}, short)
	tensors["rope_factors_long.weight"] = tensor.FromFloat32(tensor.Shape{4}, long)
	quant := map[string]gguf.QuantType{}
	for name, x := range tensors {
		if x.Ndim() == 2 && name != "token_embd.weight" {
			quant[name] = gguf.Q8_0
		}
	}
	var encoded bytes.Buffer
	if err := gguf.WriteQuantized(&encoded, &gguf.File{Metadata: meta, Tensors: tensors}, quant); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.ReadRaw(&encoded)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name               string
		total, slots, want int
		factors            []float32
	}{
		{"at original length", 32, 2, 16, short},
		{"above original length", 34, 2, 17, long},
		{"training limit", 256, 2, trained, long},
	} {
		t.Run(tc.name, func(t *testing.T) {
			engine, limit, err := openCPUEngine(&gguf.RawFileHandle{RawFile: raw}, settings{parallel: tc.slots, totalContext: tc.total}, trained)
			if err != nil {
				t.Fatal(err)
			}
			defer engine.close()
			cfg := engine.model.(*nlp.QuantLlama).Config
			profile := cfg.RoPE(cfg.Heads, 1).Profile
			if limit != tc.want || cfg.Ctx != limit || profile == nil || len(profile.Factors) != len(tc.factors) {
				t.Fatalf("advertised %d, decoder %d, profile %v", limit, cfg.Ctx, profile)
			}
			for i, want := range tc.factors {
				if profile.Factors[i] != float64(want) {
					t.Fatalf("factor %d = %g, want %g", i, profile.Factors[i], want)
				}
			}
		})
	}
}
