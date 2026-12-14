package nlp_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// spacePrefixMeta is a SentencePiece GGUF vocabulary in which "User" and
// "▁User" are both whole pieces, so the encoding shows whether a dummy ▁ was
// prepended. Token 1 is a control marker.
func spacePrefixMeta(model string, addSpacePrefix any) map[string]any {
	tokens := []any{"<unk>", "<S>", "▁", "U", "s", "e", "r", "Us", "er", "User", "▁User"}
	scores := make([]any, len(tokens))
	types := make([]any, len(tokens))
	for i := range tokens {
		scores[i], types[i] = float32(-float64(len(tokens)-i)), int32(1)
	}
	scores[9], scores[10] = float32(0), float32(0)
	types[0], types[1] = int32(2), int32(3)
	meta := map[string]any{
		"tokenizer.ggml.model":            model,
		"tokenizer.ggml.tokens":           tokens,
		"tokenizer.ggml.scores":           scores,
		"tokenizer.ggml.token_type":       types,
		"tokenizer.ggml.unknown_token_id": uint32(0),
	}
	if addSpacePrefix != nil {
		meta["tokenizer.ggml.add_space_prefix"] = addSpacePrefix
	}
	return meta
}

// TestGGUFSentencePieceSpacePrefix pins tokenizer.ggml.add_space_prefix for
// both SentencePiece loaders: absent means a dummy ▁ before the text and
// after each special marker, as in llama.cpp; false (Gemma, ERNIE/PaddleOCR-VL)
// means none.
func TestGGUFSentencePieceSpacePrefix(t *testing.T) {
	type encoder interface {
		Encode(string) []int
		EncodeSpecial(string) []int
	}
	load := map[string]func(map[string]any) (encoder, error){
		"llama": func(m map[string]any) (encoder, error) { return nlp.SPMFromGGUF(m) },
		"t5":    func(m map[string]any) (encoder, error) { return nlp.UnigramFromGGUF(m) },
	}
	for model, open := range load {
		for _, c := range []struct {
			flag             any
			plain, afterMark []int
		}{
			{nil, []int{10}, []int{1, 10}},
			{true, []int{10}, []int{1, 10}},
			{false, []int{9}, []int{1, 9}},
		} {
			tok, err := open(spacePrefixMeta(model, c.flag))
			if err != nil {
				t.Fatal(err)
			}
			if got := tok.Encode("User"); !slices.Equal(got, c.plain) {
				t.Errorf("%s add_space_prefix=%v: Encode(User) = %v, want %v", model, c.flag, got, c.plain)
			}
			if got := tok.EncodeSpecial("<S>User"); !slices.Equal(got, c.afterMark) {
				t.Errorf("%s add_space_prefix=%v: EncodeSpecial(<S>User) = %v, want %v", model, c.flag, got, c.afterMark)
			}
		}
	}
}
