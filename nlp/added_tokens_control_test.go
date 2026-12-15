package nlp_test

import (
	"slices"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// tokenizer.json added tokens flagged "special" are control markers; the
// others are ordinary added words, like GGUF's USER_DEFINED: still matched
// by EncodeSpecial, but neither reserved nor hidden from replies.
func TestJSONAddedTokensControlClassification(t *testing.T) {
	type tokenizer interface {
		EncodeSpecial(string) []int
		ContainsControlToken(string) bool
	}
	const added = `"added_tokens":[{"id":2,"content":"<|im_start|>","special":true},{"id":3,"content":"hello","special":false}]`
	bpe, err := nlp.BPEFromJSON([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},` + added + `}`))
	if err != nil {
		t.Fatal(err)
	}
	uni, err := nlp.UnigramFromJSON([]byte(`{"model":{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0]]},` + added + `}`))
	if err != nil {
		t.Fatal(err)
	}
	wp, err := nlp.WordPieceFromJSON([]byte(`{"model":{"type":"WordPiece","vocab":{"[UNK]":0,"a":1}},` + added + `}`))
	if err != nil {
		t.Fatal(err)
	}
	for name, tok := range map[string]tokenizer{"bpe": bpe, "unigram": uni, "wordpiece": wp} {
		if !tok.ContainsControlToken("<|im_start|>") || tok.ContainsControlToken("hello") {
			t.Errorf("%s: control <|im_start|>=%v hello=%v", name, tok.ContainsControlToken("<|im_start|>"), tok.ContainsControlToken("hello"))
		}
		if !slices.Equal(tok.EncodeSpecial("hello"), []int{3}) || !slices.Equal(tok.EncodeSpecial("<|im_start|>"), []int{2}) {
			t.Errorf("%s: EncodeSpecial %v %v", name, tok.EncodeSpecial("hello"), tok.EncodeSpecial("<|im_start|>"))
		}
	}
}
