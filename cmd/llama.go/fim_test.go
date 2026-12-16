package main

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp/serve"
)

func TestModelFIM(t *testing.T) {
	vocab := func(texts ...string) []any {
		out := []any{"a", "b"}
		for _, s := range texts {
			out = append(out, s)
		}
		return out
	}
	// Qwen2.5-Coder names its markers only by text.
	qwen := vocab("<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>")
	fim, ends := modelMarkers(map[string]any{}, qwen)
	if fim == nil || *fim != (serve.FIMTokens{Pre: 2, Suf: 4, Mid: 3, Rep: 6, Sep: 7}) {
		t.Errorf("Qwen markers %+v", fim)
	}
	if !slices.Equal(ends, []int{5, 6, 7}) {
		t.Errorf("Qwen end tokens %v, want pad, repo and file markers", ends)
	}
	// GGUF keys win over texts, and llama.cpp reads the deprecated keys last.
	meta := map[string]any{
		"tokenizer.ggml.fim_pre_token_id": uint32(0), "tokenizer.ggml.prefix_token_id": uint32(1),
		"tokenizer.ggml.fim_suf_token_id": uint32(3), "tokenizer.ggml.fim_mid_token_id": uint32(2),
		"tokenizer.ggml.middle_token_id": uint32(99), // outside the vocabulary
	}
	fim, _ = modelMarkers(meta, vocab("<PRE>", "<MID>"))
	if fim == nil || *fim != (serve.FIMTokens{Pre: 1, Suf: 3, Mid: 2, Rep: -1, Sep: -1}) {
		t.Errorf("keyed markers %+v", fim)
	}
	if fim, ends := modelMarkers(map[string]any{}, vocab("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_pad|>")); fim != nil || !slices.Equal(ends, []int{4}) {
		t.Errorf("without a middle marker: %+v, %v; want no infill and the pad end token", fim, ends)
	}

	model := chatTemplateModel()
	tokens := slices.Clone(qwen)
	scores := make([]any, len(tokens))
	for i := range scores {
		scores[i] = float32(0)
	}
	model.Metadata["tokenizer.ggml.tokens"], model.Metadata["tokenizer.ggml.scores"] = tokens, scores
	cfg, _, err := modelConfig(model, "")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.FIM == nil || !slices.Contains(cfg.EOS, 5) || !slices.Contains(cfg.EOS, 7) {
		t.Errorf("modelConfig FIM %+v, EOS %v", cfg.FIM, cfg.EOS)
	}
}

func TestModelMarkersPriorityAndStops(t *testing.T) {
	tokens := []any{"▁<PRE>", "<|fim_prefix|>", "<｜fim▁hole｜>", "<|middle|>", "<|fim_repo|>", "<|file_sep|>", "[PAD]", "<|im_end|>", "<|eot_id|>", "<turn|>"}
	meta := map[string]any{
		"tokenizer.ggml.eos_token_id":     uint32(8),
		"tokenizer.ggml.fim_rep_token_id": uint32(7),
		"tokenizer.ggml.fim_suf_token_id": uint32(1),
		"tokenizer.ggml.suffix_token_id":  uint32(10),
	}
	f, ends := modelMarkers(meta, tokens)
	if f == nil || *f != (serve.FIMTokens{Pre: 0, Suf: 1, Mid: 3, Rep: 7, Sep: 5}) || !slices.Equal(ends, []int{8, 7, 9, 6, 5}) {
		t.Fatalf("markers %+v, stops %v", f, ends)
	}
}

func BenchmarkModelMarkers(b *testing.B) {
	tokens := make([]any, 248320)
	for i := range tokens {
		tokens[i] = "ordinary"
	}
	copy(tokens[len(tokens)-4:], []any{"<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>", "<|im_end|>"})
	b.ReportAllocs()
	for b.Loop() {
		modelMarkers(nil, tokens)
	}
}
