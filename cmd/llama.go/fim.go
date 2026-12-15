package main

import (
	"slices"

	"github.com/jxsl13/goai/nlp/serve"
)

// fimMarker lists where llama.cpp finds one fill-in-the-middle token: GGUF
// keys, of which the last present wins, then known token texts.
type fimMarker struct {
	keys  []string
	texts []string
}

var (
	fimPre = fimMarker{[]string{"fim_pre", "prefix"}, []string{
		"<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>", "▁<PRE>",
		"<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>"}}
	fimSuf = fimMarker{[]string{"fim_suf", "suffix"}, []string{
		"<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "▁<SUF>",
		"<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>"}}
	fimMid = fimMarker{[]string{"fim_mid", "middle"}, []string{
		"<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "▁<MID>",
		"<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>"}}
	fimPad = fimMarker{[]string{"fim_pad"}, []string{"<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"}}
	fimRep = fimMarker{[]string{"fim_rep"}, []string{"<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"}}
	fimSep = fimMarker{[]string{"fim_sep"}, []string{"<|file_sep|>", "<|plamo:file_separator|>"}}
)

// find returns the marker's token ID, or -1.
func (m fimMarker) find(meta map[string]any, tokens []any) int {
	id := -1
	for _, key := range m.keys {
		if v, ok := metadataInt(meta["tokenizer.ggml."+key+"_token_id"]); ok && v < len(tokens) {
			id = v
		}
	}
	if id >= 0 {
		return id
	}
	for i, token := range tokens {
		if text, _ := token.(string); slices.Contains(m.texts, text) {
			return i
		}
	}
	return -1
}

// modelFIM finds the model's fill-in-the-middle tokens as llama.cpp does.
// It returns nil when the prefix, suffix or middle marker is missing, and
// the pad, repository and file markers that, as in llama.cpp, end
// generation.
func modelFIM(meta map[string]any, tokens []any) (*serve.FIMTokens, []int) {
	var ends []int
	for _, m := range []fimMarker{fimPad, fimRep, fimSep} {
		if id := m.find(meta, tokens); id >= 0 {
			ends = append(ends, id)
		}
	}
	f := serve.FIMTokens{
		Pre: fimPre.find(meta, tokens), Suf: fimSuf.find(meta, tokens), Mid: fimMid.find(meta, tokens),
		Rep: fimRep.find(meta, tokens), Sep: fimSep.find(meta, tokens),
	}
	if f.Pre < 0 || f.Suf < 0 || f.Mid < 0 {
		return nil, ends
	}
	return &f, ends
}
