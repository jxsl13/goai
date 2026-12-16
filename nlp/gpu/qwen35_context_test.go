package gpu

import (
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

func TestHybridProfileContextFit(t *testing.T) {
	raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{
		Metadata: map[string]any{"general.architecture": "qwen35", "qwen35.context_length": uint32(262144)},
		Tensors:  map[string]gguf.QuantTensor{"weight": {Data: make([]byte, 4096)}},
	}}
	cfg := nlp.Qwen35Config{
		Dim: 2048, Heads: 8, Vocab: 128, Hidden: 3072,
		KVHeads: 4, HeadDim: 256, KeyHeads: 2, ValueHeads: 4, StateDim: 128,
		ConvKernel: 4, Recurrent: []bool{false, true, false},
	}
	model := &nlp.QuantQwen35{Config: cfg}
	memory, err := hybridMemoryProfile(raw, model)
	if err != nil {
		t.Fatal(err)
	}
	// Two attention layers cost 8192 bytes per token. The other layer holds
	// four 128x128 f32 states and two 3x1024 f32 convolution histories.
	const fixed = (128 << 20) + 4096 + 4*(4*128*128+2*3*1024)
	const kv = 8192
	cases := []struct {
		name      string
		requested int
		known     bool
		budget    int64
		want      int
		wantError string
	}{
		{name: "unknown budget defaults to cap", want: 8192},
		{name: "default uses budget when tighter", known: true, budget: fixed + kv*2048, want: 2048},
		{name: "explicit can exceed default", requested: 16384, known: true, budget: fixed + kv*16384, want: 16384},
		{name: "explicit budget short by one byte", requested: 4096, known: true, budget: fixed + kv*4096 - 1, wantError: "KV costs 8192 bytes/token; largest context that fits is 4095 tokens"},
		{name: "budget exhausted", known: true, wantError: "largest context that fits is 0 tokens"},
		{name: "one token cannot fit", known: true, budget: fixed + kv - 1, wantError: "largest context that fits is 0 tokens"},
		{name: "exceeds checkpoint", requested: 262145, wantError: "outside [0,262144]"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := memory.fitContext(tc.requested, qwen35DefaultContext, 1, kvF16, tc.budget, tc.known, 0)
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) {
					t.Fatalf("want error containing %q, got %v", tc.wantError, err)
				}
			} else if err != nil || got != tc.want {
				t.Fatalf("got %d, %v; want %d", got, err, tc.want)
			}
		})
	}
	if memory.logitRowBytes != 4*int64(cfg.Vocab) || memory.StatePerStream != 4*(4*128*128+3*1024) ||
		memory.KVBytes(false) != kv || memory.KVBytes(true) != 4352 {
		t.Fatalf("unexpected hybrid memory components: %+v", memory)
	}
	droppedState := memory
	droppedState.StatePerStream, droppedState.singleHistory = 0, 0
	lowBudget := int64(fixed + kv - 1)
	if _, err := memory.fitContext(1, qwen35DefaultContext, 1, kvF16, lowBudget, true, 0); err == nil {
		t.Fatal("omitting recurrent state would admit an over-budget decoder")
	}
	if _, err := droppedState.fitContext(1, qwen35DefaultContext, 1, kvF16, lowBudget, true, 0); err != nil {
		t.Fatalf("recurrent-state mutation did not change the result: %v", err)
	}
	const slots = 4
	const batchFixed = (128 << 20) + 4096 + slots*4*(4*128*128+3*1024)
	if got, err := memory.fitContext(0, qwen35DefaultContext, slots, kvF16, batchFixed+slots*kv*1024, true, 0); err != nil || got != 1024 {
		t.Fatalf("want 1024 tokens per batch slot, got %d, %v", got, err)
	}
	saved := memory.TrainedContext
	memory.TrainedContext = 4096
	if got, err := memory.fitContext(0, qwen35DefaultContext, 1, kvF16, 0, false, 0); err != nil || got != 4096 {
		t.Fatalf("want checkpoint cap 4096, got %d, %v", got, err)
	}
	memory.TrainedContext = saved
	const q8BytesPerToken = 4352
	if got, err := memory.fitContext(0, qwen35DefaultContext, 1, kvQ8, fixed+q8BytesPerToken*2048, true, 0); err != nil || got != 2048 {
		t.Fatalf("want Q8 budget capacity 2048, got %d, %v", got, err)
	}
}
