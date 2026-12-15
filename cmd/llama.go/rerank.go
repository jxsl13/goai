package main

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/serve"
)

// rankHead is llama.cpp's classification head for rank pooling: the pooled
// state times cls.output (plus its bias), then a softmax for Qwen3. The first
// value is the score llama-server reports.
type rankHead struct {
	weight  []float32 // [labels, width]
	bias    []float32
	labels  int
	softmax bool
	last    bool // causal models pool their last token
}

func readRankHead(raw *gguf.RawFileHandle, arch string, width int) (*rankHead, error) {
	if _, ok := raw.Tensors["cls.weight"]; ok {
		return nil, fmt.Errorf("llama.go: reranking with a dense classifier (cls.weight) is not supported")
	}
	w, ok := raw.Tensors["cls.output.weight"]
	if !ok {
		return nil, fmt.Errorf("llama.go: rank pooling needs a model with a classifier (cls.output.weight)")
	}
	t, err := w.Dequantize()
	if err != nil {
		return nil, fmt.Errorf("llama.go: read cls.output.weight: %w", err)
	}
	if len(t.Shape()) != 2 || t.Shape()[1] != width || t.Shape()[0] < 1 {
		return nil, fmt.Errorf("llama.go: cls.output.weight has shape %v, want [labels %d]", t.Shape(), width)
	}
	head := &rankHead{
		weight: t.Storage().F32(), labels: t.Shape()[0],
		softmax: arch == "qwen3" || arch == "qwen3vl", last: arch != "bert",
	}
	if b, ok := raw.Tensors["cls.output.bias"]; ok {
		bt, err := b.Dequantize()
		if err != nil || len(bt.Storage().F32()) != head.labels {
			return nil, fmt.Errorf("llama.go: invalid cls.output.bias")
		}
		head.bias = bt.Storage().F32()
	}
	return head, nil
}

func (h *rankHead) score(state []float32) []float32 {
	out := make([]float32, h.labels)
	for i := range out {
		var sum float64
		for j, x := range state {
			sum += float64(h.weight[i*len(state)+j]) * float64(x)
		}
		if h.bias != nil {
			sum += float64(h.bias[i])
		}
		out[i] = float32(sum)
	}
	if h.softmax {
		peak := out[0]
		for _, v := range out {
			peak = max(peak, v)
		}
		var total float64
		for i, v := range out {
			e := math.Exp(float64(v - peak))
			out[i] = float32(e)
			total += e
		}
		for i := range out {
			out[i] = float32(float64(out[i]) / total)
		}
	}
	return out
}

// rerankTokens fills the separators of a prompt without a rerank template, as
// llama-server's format_prompt_rerank: EOS (or SEP when there is no EOS)
// after the query and the document when the vocabulary adds EOS, and SEP
// between them when it adds SEP.
func rerankTokens(meta map[string]any, vocab []any, r *serve.Reranking) error {
	sep, hasSEP := embeddingToken(meta, vocab, []string{"seperator", "separator"}, "[SEP]")
	eos, hasEOS := metadataInt(meta["tokenizer.ggml.eos_token_id"])
	if !hasEOS || eos >= len(vocab) {
		eos, hasEOS = sep, hasSEP
	}
	addSEP, ok := meta["tokenizer.ggml.add_sep_token"].(bool)
	if !ok {
		addSEP = meta["tokenizer.ggml.model"] == "bert" // llama.cpp's WPM default
	}
	r.AddEOS = meta["tokenizer.ggml.add_eos_token"] == true
	if r.AddEOS && !hasEOS || addSEP && !hasSEP {
		return fmt.Errorf("llama.go: the reranker's vocabulary lacks the EOS or SEP token its prompt needs")
	}
	r.EOS = eos
	if addSEP {
		r.SEP = &sep
	}
	return nil
}
