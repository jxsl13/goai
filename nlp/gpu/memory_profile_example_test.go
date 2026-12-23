package gpu_test

import (
	"fmt"
	"os"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func exampleMemoryProfile() gpu.ModelMemory {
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
	file, err := os.CreateTemp("", "goai-memory-*.gguf")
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
	return memory
}

func ExampleModelMemory() {
	memory := exampleMemoryProfile()
	fmt.Println(memory.TrainedContext, memory.KVBytes(false))
	fmt.Println(memory.ProjectedMetalBytes(128, 2) > memory.MetalWeights)
	// Output:
	// 128 512
	// true
}

func ExampleModelMemory_RequestKVBytes() {
	memory := exampleMemoryProfile()
	for _, request := range []gpu.MetalMemoryRequest{
		{Paged: true},
		{Paged: true, Q8: true},
		{Paged: true, Q8: true, Q4Values: true},
	} {
		fmt.Println(memory.RequestKVBytes(request))
	}
	// Output:
	// 512
	// 272
	// 216
}

func ExampleModelMemory_DecodeCost() {
	memory := exampleMemoryProfile()
	measured := []gpu.DecodeTiming{{Streams: 2, KVTokens: 256, Step: 20 * time.Millisecond}}
	cost := memory.DecodeCost(measured, 160e9, false)
	fmt.Println(cost.StepTime(2, 256))
	// Output:
	// 20ms
}

func ExampleModelMemory_RoutedDecode() {
	// This Llama fixture uses a dense feed-forward layer.
	memory := exampleMemoryProfile()
	fmt.Println(memory.RoutedDecode())
	// Output:
	// false
}

func ExampleDraftMemory() {
	draft := gpu.DraftMemory{FixedScratch: 4096, ScratchPerRow: 256}
	fmt.Println(draft.FixedScratch+4*draft.ScratchPerRow, "bytes")
	// Output:
	// 5120 bytes
}

func ExampleMetalMemoryRequest() {
	memory := exampleMemoryProfile()
	plan, err := memory.PlanMetalMemory(gpu.MetalMemoryRequest{
		Budget: 1 << 30, Slots: 2, Context: 128, Paged: true,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.Context, plan.PoolTokens)
	// Output:
	// 128 256
}

func ExampleMetalMemoryCapacity() {
	memory := exampleMemoryProfile()
	plan, err := memory.PlanMetalMemory(gpu.MetalMemoryRequest{
		Budget: 1 << 30, Slots: 2, Context: 64, Paged: true, PoolTokens: 100,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(plan.PoolTokens, plan.PoolBytes)
	// Output:
	// 128 65536
}

func ExampleModelMemory_UnifiedBudget() {
	const gib = 1 << 30
	m := gpu.ModelMemory{HostExpertBytes: 4 * gib}
	fmt.Println(m.UnifiedBudget(24*gib, 18*gib) / gib)
	fmt.Println(m.UnifiedBudget(20*gib, 18*gib) / gib)
	// Output:
	// 22
	// 20
}

func ExampleModelMemory_MinimumMetalBudget() {
	memory := exampleMemoryProfile()
	request := gpu.MetalMemoryRequest{Slots: 2, Context: 64, Paged: true}
	bytes, err := memory.MinimumMetalBudget(request)
	if err != nil {
		panic(err)
	}
	request.Budget = bytes
	capacity, err := memory.PlanMetalMemory(request)
	if err != nil {
		panic(err)
	}
	fmt.Println(capacity.Context, capacity.PoolTokens)
	// At the minimum budget there is no spare room for optional MLA scores.
	fmt.Println(memory.MLAPrefillWorkspace(request, capacity))
	// Output:
	// 64 64
	// 0
}

// Keep as many experts of a mixture-of-experts model in memory as 8 GiB hold.
func ExampleModelMemory_StreamExperts() {
	memory := exampleMemoryProfile()
	size, experts := memory.ExpertSlotBytes()
	if size == 0 {
		fmt.Println("no routed experts")
		return
	}
	slots := min(experts, int(8<<30/size))
	streamed, err := memory.StreamExperts(slots)
	if err != nil {
		panic(err)
	}
	fmt.Println(streamed.MetalWeights, "bytes with", slots, "experts per layer")
	// Output: no routed experts
}
