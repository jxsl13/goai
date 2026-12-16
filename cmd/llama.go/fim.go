package main

import (
	"slices"

	"github.com/jxsl13/goai/nlp/serve"
)

// modelMarkers resolves fill-in-the-middle and stop tokens in one vocabulary
// pass. The last valid GGUF key wins. Otherwise use the first matching ID.
func modelMarkers(meta map[string]any, tokens []any) (*serve.FIMTokens, []int) {
	lookup := func(keys ...string) int {
		for i := len(keys) - 1; i >= 0; i-- {
			if id, ok := metadataInt(meta["tokenizer.ggml."+keys[i]+"_token_id"]); ok && id < len(tokens) {
				return id
			}
		}
		return -1
	}
	var ends []int
	for _, name := range []string{"eos", "eot", "eom"} {
		if id := lookup(name); id >= 0 {
			ends = append(ends, id)
		}
	}
	f := serve.FIMTokens{
		Pre: lookup("fim_pre", "prefix"), Suf: lookup("fim_suf", "suffix"), Mid: lookup("fim_mid", "middle"),
		Rep: lookup("fim_rep"), Sep: lookup("fim_sep"),
	}
	pad := lookup("fim_pad")
	for i, token := range tokens {
		text, _ := token.(string)
		var marker *int
		switch text {
		case "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<turn|>":
			if !slices.Contains(ends, i) {
				ends = append(ends, i)
			}
			continue
		case "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>", "▁<PRE>",
			"<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>":
			marker = &f.Pre
		case "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "▁<SUF>",
			"<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>":
			marker = &f.Suf
		case "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "▁<MID>",
			"<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>":
			marker = &f.Mid
		case "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]":
			marker = &pad
		case "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>":
			marker = &f.Rep
		case "<|file_sep|>", "<|plamo:file_separator|>":
			marker = &f.Sep
		default:
			continue
		}
		if *marker < 0 {
			*marker = i
		}
	}
	// These stop generation even if the infill triplet is incomplete.
	for _, id := range []int{pad, f.Rep, f.Sep} {
		if id >= 0 && !slices.Contains(ends, id) {
			ends = append(ends, id)
		}
	}
	if f.Pre < 0 || f.Suf < 0 || f.Mid < 0 {
		return nil, ends
	}
	return &f, ends
}
