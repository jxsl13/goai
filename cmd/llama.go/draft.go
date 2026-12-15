package main

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
)

// draftSettings are llama-server's --spec-draft-* options for a separate
// draft model.
type draftSettings struct {
	path     string
	max, min int
	pMin     float64
}

func (d draftSettings) validate(mode gpu.SpeculativeMode) error {
	switch {
	case mode == gpu.SpeculativeDraft && d.path == "":
		return fmt.Errorf("llama.go: --speculative draft (--spec-type draft-simple) needs --spec-draft-model")
	case d.max < 1 || d.max > 24 || d.min < 0 || d.pMin < 0 || d.pMin > 1:
		return fmt.Errorf("llama.go: --spec-draft-n-max must be 1 to 24, --spec-draft-n-min at least 0, and --spec-draft-p-min 0 to 1")
	}
	return nil
}

// draftVocabularyMatches checks that the draft model speaks the target's
// tokens, as llama.cpp's common_speculative_are_compatible: the same
// tokenizer type, BOS/EOS handling and token text from ID 5 on. llama.go
// also needs the draft vocabulary to hold every target token ID.
func draftVocabularyMatches(target, draft map[string]any) error {
	keys := []string{"tokenizer.ggml.model", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"}
	// The special IDs matter only when the tokenizer inserts them.
	if target["tokenizer.ggml.add_bos_token"] == true {
		keys = append(keys, "tokenizer.ggml.bos_token_id")
	}
	if target["tokenizer.ggml.add_eos_token"] == true {
		keys = append(keys, "tokenizer.ggml.eos_token_id")
	}
	for _, key := range keys {
		t, d := target[key], draft[key]
		if key != "tokenizer.ggml.model" && t == nil {
			t = false // an absent add_*_token flag means false
		}
		if key != "tokenizer.ggml.model" && d == nil {
			d = false
		}
		if fmt.Sprint(t) != fmt.Sprint(d) {
			return fmt.Errorf("llama.go: the draft model's %s (%v) differs from the target's (%v)", key, d, t)
		}
	}
	tv, _ := target["tokenizer.ggml.tokens"].([]any)
	dv, _ := draft["tokenizer.ggml.tokens"].([]any)
	if len(tv) == 0 || len(dv) < len(tv) || len(dv)-len(tv) > 128 {
		return fmt.Errorf("llama.go: the draft vocabulary has %d tokens, the target's %d", len(dv), len(tv))
	}
	if !slices.Equal(tv[min(5, len(tv)):], dv[min(5, len(tv)):len(tv)]) {
		return fmt.Errorf("llama.go: the draft and target vocabularies assign different tokens")
	}
	return nil
}

// openDraftModel opens the draft GGUF as a batched Metal decoder with the
// target's slots and context, so every request can draft.
func openDraftModel(target *gguf.RawFileHandle, cfg settings, plan Plan) (*gpu.DraftModel, func(), error) {
	raw, err := gguf.OpenRawModelShards(cfg.draft.path, nil, cfg.loadMode)
	if err != nil {
		return nil, nil, fmt.Errorf("llama.go: --spec-draft-model: %w", err)
	}
	if err := draftVocabularyMatches(target.Metadata, raw.Metadata); err != nil {
		raw.Close()
		return nil, nil, err
	}
	dec, err := gpu.NewBatchedMetalFromGGUF(raw, plan.Capacity, plan.MaxContext)
	if err != nil {
		raw.Close()
		return nil, nil, fmt.Errorf("llama.go: --spec-draft-model: %w", err)
	}
	draft := &gpu.DraftModel{Decoder: dec, Max: cfg.draft.max, Min: cfg.draft.min, MinProbability: float32(cfg.draft.pMin)}
	return draft, func() { raw.Close() }, nil
}
