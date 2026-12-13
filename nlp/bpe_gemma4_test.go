package nlp_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

func TestGemma4BPEFromGGUF(t *testing.T) {
	tok, err := nlp.BPEFromGGUF(map[string]any{
		"tokenizer.ggml.model": "gemma4",
		"tokenizer.ggml.tokens": []any{
			"<bos>", "a", "▁", "▁a", "▁a▁", "▁a▁a", "\n", "\n\n",
			"é", "<0xF0>", "<0x9F>", "<0xA6>", "<0x80>", "a\n",
		},
		"tokenizer.ggml.merges": []any{"▁ a", "▁a ▁a", "a \n"},
		"tokenizer.ggml.token_type": []any{
			int32(3), int32(1), int32(1), int32(1), int32(1), int32(1), int32(1),
			int32(1), int32(1), int32(6), int32(6), int32(6), int32(6), int32(1),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		text string
		want []int
	}{
		{"<bos> a a\n\né🦀", []int{0, 5, 7, 8, 9, 10, 11, 12}},
		{"a\n", []int{1, 6}},
	} {
		got := tok.EncodeSpecial(tc.text)
		if !slices.Equal(got, tc.want) {
			t.Fatalf("EncodeSpecial(%q) = %v, want %v", tc.text, got, tc.want)
		}
		if result := tok.Decode(got); result != tc.text {
			t.Fatalf("Decode(%v) = %q, want %q", got, result, tc.text)
		}
	}
	if ids := tok.Encode("<bos>"); slices.Contains(ids, 0) {
		t.Fatalf("literal control marker became a special token: %v", ids)
	}
}
