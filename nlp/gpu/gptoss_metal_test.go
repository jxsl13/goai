//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

type gptOSSLogitsRecorder struct {
	rows [][]float64
	next int
}

func (s *gptOSSLogitsRecorder) Sample(logits []float64) int {
	s.rows = append(s.rows, slices.Clone(logits))
	return s.next
}

func (s *gptOSSLogitsRecorder) SampleWithHistory(logits []float64, _ []int) int {
	return s.Sample(logits)
}

func TestMappedGPTOSSMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := gptOSSFixture(t)
	cpu, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	d, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.kvStorage != kvF16 || d.table != nil || d.mappedEmbed.Shape == nil ||
		d.blocks[0].attentionWindow != 8 || d.blocks[1].attentionWindow != 0 ||
		d.blocks[0].expertBias[0] == nil || d.blocks[0].attentionSinks == nil {
		t.Fatal("GPT-OSS did not use mapped experts, learned sinks, and an alternating window")
	}
	prompt := make([]int, 18)
	for i := range prompt {
		prompt[i] = (i*13 + 19) % d.Vocab()
	}
	capture := &gptOSSLogitsRecorder{next: 25}
	if _, err := cpu.Generate(prompt, 2, capture); err != nil {
		t.Fatal(err)
	}
	prefill, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	decode, err := d.Step(capture.next, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range [][]float32{prefill, decode} {
		for j, want := range capture.rows[i] {
			if delta := math.Abs(float64(got[j]) - want); !(delta < 0.008*max(1, math.Abs(want))) {
				t.Fatalf("stage %d logit %d: Metal=%g CPU=%g", i, j, got[j], want)
			}
		}
	}
}

func gptOSSFixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	const dim, heads, kvHeads, headDim, hidden, experts, vocab = 64, 4, 2, 64, 96, 3, 32
	metadata := map[string]any{
		"general.architecture": "gpt-oss",
		"gpt-oss.block_count":  uint32(2), "gpt-oss.context_length": uint32(64),
		"gpt-oss.embedding_length": uint32(dim), "gpt-oss.feed_forward_length": uint32(hidden),
		"gpt-oss.attention.head_count": uint32(heads), "gpt-oss.attention.head_count_kv": uint32(kvHeads),
		"gpt-oss.attention.key_length": uint32(headDim), "gpt-oss.attention.value_length": uint32(headDim),
		"gpt-oss.attention.sliding_window": uint32(8), "gpt-oss.expert_count": uint32(experts),
		"gpt-oss.expert_used_count": uint32(2), "gpt-oss.expert_feed_forward_length": uint32(hidden),
		"gpt-oss.rope.scaling.type": "yarn", "gpt-oss.rope.scaling.factor": float32(4),
		"gpt-oss.rope.scaling.original_context_length": uint32(16), "gpt-oss.rope.freq_base_swa": float32(5000),
	}
	weights := map[string]*tensor.Tensor{}
	quant := map[string]gguf.QuantType{}
	seed := 0
	add := func(name string, qt gguf.QuantType, mean, scale float32, shape ...int) {
		x := tensor.New(tensor.F32, tensor.Shape(shape))
		seed++
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = mean + scale*float32((i*73+seed*19+i/127)%173-86)/86
		}
		weights[name], quant[name] = x, qt
	}
	add("token_embd.weight", gguf.Q8_0, 0, 0.25, vocab, dim)
	add("output.weight", gguf.Q8_0, 0, 0.0625, vocab, dim)
	add("output_norm.weight", gguf.F32, 1, 0.125, dim)
	for i := 0; i < 2; i++ {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_q.weight", gguf.Q8_0, 0, 0.125, heads*headDim, dim)
		add(p+"attn_k.weight", gguf.Q8_0, 0, 0.125, kvHeads*headDim, dim)
		add(p+"attn_v.weight", gguf.Q8_0, 0, 0.125, kvHeads*headDim, dim)
		add(p+"attn_output.weight", gguf.Q8_0, 0, 0.0625, dim, heads*headDim)
		add(p+"attn_norm.weight", gguf.F32, 1, 0.125, dim)
		add(p+"post_attention_norm.weight", gguf.F32, 1, 0.125, dim)
		add(p+"attn_sinks.weight", gguf.F32, 1, 0.5, heads)
		add(p+"attn_q.bias", gguf.F32, 0, 0.125, heads*headDim)
		add(p+"attn_k.bias", gguf.F32, 0, 0.125, kvHeads*headDim)
		add(p+"attn_v.bias", gguf.F32, 0, 0.125, kvHeads*headDim)
		add(p+"attn_output.bias", gguf.F32, 0, 0.125, dim)
		add(p+"ffn_gate_inp.weight", gguf.F32, 0, 0.0625, experts, dim)
		add(p+"ffn_gate_inp.bias", gguf.F32, 0, 0.5, experts)
		add(p+"ffn_gate_exps.weight", gguf.MXFP4, 0, 0.0625, experts, hidden, dim)
		add(p+"ffn_up_exps.weight", gguf.MXFP4, 0, 0.0625, experts, hidden, dim)
		add(p+"ffn_down_exps.weight", gguf.MXFP4, 0, 0.0625, experts, dim, hidden)
		add(p+"ffn_gate_exps.bias", gguf.F32, 0, 0.25, experts, hidden)
		add(p+"ffn_up_exps.bias", gguf.F32, 0, 0.25, experts, hidden)
		add(p+"ffn_down_exps.bias", gguf.F32, 0, 0.25, experts, dim)
	}
	file, err := os.Create(filepath.Join(t.TempDir(), "gpt-oss.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	writeErr := gguf.WriteQuantized(file, &gguf.File{Version: 3, Metadata: metadata, Tensors: weights}, quant)
	closeErr := file.Close()
	if writeErr != nil || closeErr != nil {
		t.Fatalf("write fixture: %v, close: %v", writeErr, closeErr)
	}
	raw, err := gguf.OpenRawModel(file.Name())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	return raw
}
