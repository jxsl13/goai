package main

import (
	"fmt"
	"os"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func ExampleAdmissionPolicy() {
	policy := AdmissionPolicy{
		Adaptive: true, MinStreamTPS: 10, MinThroughputGain: 0.01,
		StallBudget: 200 * time.Millisecond,
		cost: gpu.FitDecodeCost([]gpu.DecodeTiming{
			{Streams: 1, KVTokens: 0, Step: 50 * time.Millisecond},
			{Streams: 2, KVTokens: 0, Step: 80 * time.Millisecond},
			{Streams: 3, KVTokens: 0, Step: 120 * time.Millisecond},
		}, 0, 0),
	}
	fmt.Println(policy.permits(gpu.AdmissionState{Running: 1}), policy.permits(gpu.AdmissionState{Running: 2}))
	// Output:
	// true false
}

func ExamplePlan() {
	model, err := nlp.NewLlama(nlp.LlamaConfig{
		Vocab: 64, Ctx: 128, Dim: 256, Heads: 4, KVHeads: 2,
		Layers: 1, Hidden: 512, Eps: 1e-5, RopeBase: 10000,
	}, 42)
	if err != nil {
		panic(err)
	}
	meta, tensors := nlp.LlamaToGGUF(model)
	types := make(map[string]gguf.QuantType)
	for name, tensor := range tensors {
		if tensor.Ndim() == 2 {
			types[name] = gguf.Q8_0
		}
	}
	file, err := os.CreateTemp("", "goai-plan-*.gguf")
	if err != nil {
		panic(err)
	}
	defer os.Remove(file.Name())
	if err := gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, types); err != nil {
		_ = file.Close()
		panic(err)
	}
	if err := file.Close(); err != nil {
		panic(err)
	}
	raw, err := gguf.OpenRawModel(file.Name())
	if err != nil {
		panic(err)
	}
	defer raw.Close()
	memory, err := gpu.ProfileGGUF(raw)
	if err != nil {
		panic(err)
	}
	plan, err := MakePlan(planningHost(32), memory, nil, settings{
		parallel: 1, slotContext: 128, batchSize: 512,
		userSet: map[string]bool{"parallel": true, "kv-unified-per-slot": true},
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.Capacity, plan.MaxContext, plan.Admission.Adaptive)
	// Output:
	// 1 128 false
}
