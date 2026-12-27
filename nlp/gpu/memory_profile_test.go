package gpu

import (
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/gemmatext"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestDenseProfileContextFit(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{
		Metadata: map[string]any{"general.architecture": "qwen3"},
		Tensors: map[string]gguf.QuantTensor{
			"token_embd.weight": {Shape: tensor.Shape{64, 256}, Data: make([]byte, 1024)},
			"output.weight":     {Shape: tensor.Shape{64, 256}, Data: make([]byte, 2048)},
		},
	}}
	model := &nlp.QuantLlama{
		Config: nlp.LlamaConfig{Dim: 256, Heads: 4, KVHeads: 2, Hidden: 512, Ctx: 4096, Vocab: 64},
		Blocks: []*nlp.QuantBlock{
			{Wq: &nn.QuantLinear{Out: 512}}, {Wq: &nn.QuantLinear{Out: 512}},
		},
	}
	memory, err := denseMemoryProfile(raw, model)
	if err != nil {
		t.Fatal(err)
	}
	const kvPerToken = 2 * 2 * 128 * 2 * 2
	// Paged Q8 stores one byte per channel plus one binary16 scale per 32.
	const q8PerToken = 2 * 2 * (2*128 + 2*128/16)
	if memory.logitRowBytes != 4*int64(model.Config.Vocab) || memory.KVBytes(false) != kvPerToken || memory.KVBytes(true) != q8PerToken || memory.StatePerStream != 0 ||
		memory.Weights != 3072 || memory.MetalWeights != 2048 || memory.ScratchPerRow <= 0 {
		t.Fatalf("unexpected dense profile %+v", memory)
	}
	const slots, requested = 4, 2048
	budget := memory.Weights + decoderMemoryReserve + kvPerToken*requested*slots
	if got, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget, true, 0); err != nil || got != requested {
		t.Fatalf("exact contiguous budget: got %d,%v", got, err)
	}
	if _, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget-1, true, 0); err == nil ||
		!strings.Contains(err.Error(), "largest context that fits is 2047") {
		t.Fatalf("one-byte short contiguous budget: %v", err)
	}
	pool := int64(kvPerToken * requested)
	budget = memory.Weights + decoderMemoryReserve + pool + 4*slots*int64(metalKVPages(requested))
	if got, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget, true, pool); err != nil || got != requested {
		t.Fatalf("shared pool charged per stream: got %d,%v", got, err)
	}
	if _, err := memory.fitContext(requested, memory.TrainedContext, slots, kvF16, budget-1, true, pool); err == nil {
		t.Fatal("accepted a shared pool exceeding the budget")
	}
}

func TestWindowedProfileContextFit(t *testing.T) {
	m := ModelMemory{
		architecture: "spark2_5", TrainedContext: 16384, Weights: 1024,
		KVPerToken: map[kvStorage]int64{kvF16: 128},
		windowKV: []windowKVMemory{
			{maxTokens: 2047 + windowDecoderRows, bytesPerToken: 512},
			{maxTokens: 511 + windowDecoderRows, bytesPerToken: 256},
		},
	}
	for _, ctx := range []int{64, 800, 8192} {
		const streams = 2
		first := int64(min(ctx, 2047+windowDecoderRows))
		second := int64(min(ctx, 511+windowDecoderRows))
		cache := streams * (128*int64(ctx) + 512*first + 256*second)
		budget := m.Weights + decoderMemoryReserve + cache
		if got := m.ProjectedMetalBytes(ctx, streams); got != cache {
			t.Fatalf("context %d: projected %d bytes, want %d", ctx, got, cache)
		}
		if got, err := m.fitContext(ctx, m.TrainedContext, streams, kvF16, budget, true, 0); err != nil || got != ctx {
			t.Fatalf("context %d in exact budget: got %d,%v", ctx, got, err)
		}
		if got, err := m.fitContext(0, m.TrainedContext, streams, kvF16, budget-1, true, 0); err != nil || got != ctx-1 {
			t.Fatalf("context %d with one byte less: got %d,%v", ctx, got, err)
		}
	}
}

func TestResidentMoEQKVExpansionBytes(t *testing.T) {
	q := &nn.QuantLinear{QT: gguf.Q4_K, In: 2048, Out: 4096}
	k := &nn.QuantLinear{QT: gguf.Q4_K, In: 2048, Out: 512}
	v := &nn.QuantLinear{QT: gguf.Q6_K, In: 2048, Out: 512}
	if got, want := residentMoEQKVExpansionBytes(q, k, v), int64(2*2048*(4096+512+512)); got != want {
		t.Fatalf("mixed QKV expansion requires %d bytes, want %d", got, want)
	}
	v.QT = gguf.Q4_K
	if got := residentMoEQKVExpansionBytes(q, k, v); got != 0 {
		t.Fatalf("same-quant QKV allocated an unexpected %d bytes", got)
	}
	v.QT = gguf.Q8_0
	if got := residentMoEQKVExpansionBytes(q, k, v); got != 0 {
		t.Fatalf("unsupported mixed QKV allocated an unexpected %d bytes", got)
	}
}

func TestMetalMemoryPlanIncludesDraftResidency(t *testing.T) {
	const context, slots = 2048, 2
	m := ModelMemory{
		TrainedContext: context, Weights: 64 << 20, FixedScratch: 128 << 20,
		KVPerToken: map[kvStorage]int64{kvF16: 512}, StatePerStream: 512,
		Draft: &DraftMemory{KVPerToken: map[kvStorage]int64{kvF16: 128},
			FixedScratch: 16 << 20, StatePerStream: 1024},
	}
	want := m.Weights + m.FixedScratch + m.Draft.FixedScratch +
		slots*(m.StatePerStream+m.Draft.StatePerStream+context*(512+128))
	req := MetalMemoryRequest{Budget: want, Slots: slots, Context: context, UseDraft: true}
	if plan, err := m.PlanMetalMemory(req); err != nil || plan.Context != context {
		t.Fatalf("fit exact target and draft budget: %+v, %v", plan, err)
	}
	req.Budget--
	if _, err := m.PlanMetalMemory(req); err == nil {
		t.Fatal("accepted target and draft with a one-byte budget shortfall")
	}
	req.UseDraft = false
	if _, err := m.PlanMetalMemory(req); err != nil {
		t.Fatalf("rejecting target without the optional draft: %v", err)
	}
}

func TestDenseLoRAFit(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "llama"}}}
	model := &nlp.QuantLlama{
		Config: nlp.LlamaConfig{Dim: 256, Heads: 4, KVHeads: 2, Hidden: 512, Ctx: 4096, Vocab: 64},
		Blocks: []*nlp.QuantBlock{{Wq: &nn.QuantLinear{Out: 256}}},
	}
	adapter := &nlp.LoRAAdapter{Pairs: map[string]nlp.LoRAPair{
		"blk.0.attn_k.weight":   {A: tensor.New(tensor.F32, tensor.Shape{8, 256}), B: tensor.New(tensor.F32, tensor.Shape{128, 8})},
		"blk.0.ffn_gate.weight": {A: tensor.New(tensor.F32, tensor.Shape{8, 256}), B: tensor.New(tensor.F32, tensor.Shape{512, 8})},
	}}
	base, err := denseMemoryProfile(raw, model)
	if err != nil {
		t.Fatal(err)
	}
	with, err := denseMemoryProfile(raw, model, metalLoRAAdapter{adapter: adapter, scale: 0})
	if err != nil {
		t.Fatal(err)
	}
	base.Batchable, with.Batchable = true, true
	// K needs a full QKV output band, gate needs no up band. Both share
	// the same rank mask and temporary projection across the two groups.
	const weights = 4 * 8 * ((256 + 256 + 128 + 128) + (256 + 512))
	const scratch = 4 * (8 + 8)
	if with.Weights-base.Weights != weights || with.MetalWeights-base.MetalWeights != weights ||
		with.FixedScratch-base.FixedScratch != scratch || with.ScratchPerRow-base.ScratchPerRow != scratch {
		t.Fatalf("unexpected LoRA profile: base %+v, with adapters %+v", base, with)
	}
	for _, paged := range []bool{false, true} {
		req := MetalMemoryRequest{Slots: 2, Context: 128, ScratchRows: 16, Paged: paged}
		req.Budget = decoderMemoryReserve + weights + 15*with.ScratchPerRow + 256*with.KVBytes(false)
		if paged {
			req.PoolTokens = 256
			req.Budget += 4 * 2 * int64(metalKVPages(128))
		}
		if _, err := with.PlanMetalMemory(req); err != nil {
			t.Fatalf("paged=%v: %v", paged, err)
		}
		req.Budget--
		if _, err := with.PlanMetalMemory(req); err == nil {
			t.Fatalf("paged=%v: accepted one byte short", paged)
		}
		if _, err := base.PlanMetalMemory(req); err != nil {
			t.Fatalf("paged=%v: base should fit: %v", paged, err)
		}
	}
}

func TestMetalBatchLogitsBudget(t *testing.T) {
	const vocab = 248320
	const row = 4 * vocab
	const ctx = 64
	m := ModelMemory{Batchable: true, TrainedContext: 4096, FixedScratch: row + 4096, logitRowBytes: row,
		KVPerToken: map[kvStorage]int64{kvF16: 1024}}
	for _, slots := range []int{1, 16, 128, 256, 512} {
		for _, paged := range []bool{false, true} {
			req := MetalMemoryRequest{Slots: slots, Paged: paged, Context: ctx}
			scratch := m.FixedScratch
			if slots > 1 {
				scratch += int64(slots) * row
			}
			req.Budget = max(decoderMemoryReserve, scratch)
			if paged {
				req.PoolTokens = ctx
				req.Budget += ctx*1024 + 4*int64(slots)*int64(metalKVPages(ctx))
			} else {
				req.Budget += int64(slots) * ctx * 1024
			}
			if _, err := m.PlanMetalMemory(req); err != nil {
				t.Fatalf("slots=%d paged=%v exact budget: %v", slots, paged, err)
			}
			req.Budget--
			if _, err := m.PlanMetalMemory(req); err == nil {
				t.Fatalf("slots=%d paged=%v accepted one byte short", slots, paged)
			}
			if got := m.ProjectedMetalBytes(ctx, slots); got != m.FixedScratch+int64(slots)*ctx*1024 {
				t.Fatalf("construction estimate included lazy logits: %d", got)
			}
		}
	}
	m.logitRowBytes = 4 << 20
	if _, err := m.fixedMetalBytes(512); err == nil {
		t.Fatal("accepted a logits buffer exceeding the signed 32-bit Metal byte limit")
	}
}

func TestMetalDraftLogitsBudget(t *testing.T) {
	const row = 1 << 20
	m := ModelMemory{TrainedContext: 1024, FixedScratch: decoderMemoryReserve, logitRowBytes: row,
		KVPerToken: map[kvStorage]int64{kvF16: 1024}, Draft: &DraftMemory{KVPerToken: map[kvStorage]int64{kvF16: 128}}}
	for _, tc := range []struct{ slots, target, draft int }{
		{1, 4, 0}, {3, 8, 3}, {16, 32, 16}, {32, 48, 24}, {128, 128, 24},
	} {
		req := MetalMemoryRequest{Slots: tc.slots, Context: 128, UseDraft: true,
			Budget: decoderMemoryReserve + int64(tc.target+tc.draft)*row + int64(tc.slots)*128*(1024+128)}
		if _, err := m.PlanMetalMemory(req); err != nil {
			t.Fatalf("%d slots: %v", tc.slots, err)
		}
		req.Budget--
		if _, err := m.PlanMetalMemory(req); err == nil {
			t.Fatalf("%d slots accepted a short draft budget", tc.slots)
		}
	}
}

func TestGemma3PagedKVProfile(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{"general.architecture": "gemma3"}}}
	layer := gemmatext.DenseLayer{Heads: 4, KVHeads: 2, HeadWidth: 256, Gate: &nn.QuantLinear{Out: 1024}}
	c := gemmatext.DenseModel{Dim: 512, Context: 4096, Embedding: gguf.QuantTensor{Shape: tensor.Shape{128, 512}}, Layers: []gemmatext.DenseLayer{layer, layer}}
	m, err := gemma3MemoryProfile(raw, c)
	if err != nil {
		t.Fatal(err)
	}
	if m.KVBytes(true) != 2*2*2*256*17/16 || m.KVBytes(true)*64 != m.KVBytes(false)*34 {
		t.Fatalf("incorrect Gemma 3 KV costs: %v", m.KVPerToken)
	}
	if got := m.RequestKVBytes(MetalMemoryRequest{Q8: true, Q4Values: true}); got*128 != m.KVBytes(false)*54 {
		t.Fatalf("four-bit values cost %d bytes per token: %v", got, m.KVPerToken)
	}
}
