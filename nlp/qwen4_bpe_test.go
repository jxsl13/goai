package nlp

import (
	"encoding/json"
	"fmt"
	"slices"
	"testing"
)

func TestQwen4Split(t *testing.T) {
	for _, tc := range []struct {
		text string
		want []string
	}{
		{"foo_bar(中文)\r\n 19", []string{"foo", "_bar", "(中文", ")\r\n", " ", "1", "9"}},
		{"I'LL we'd e\u0301", []string{"I", "'LL", " we", "'d", " e\u0301"}},
		{"\tfoo\n \n  bar ", []string{"\tfoo", "\n \n", " ", " bar", " "}},
		{" !\n", []string{" !\n"}},
		{"a\u0308\u093f١Ⅳ层", []string{"a\u0308\u093f", "١", "Ⅳ", "层"}},
		{"\u202fß..Foo", []string{"\u202fß", "..", "Foo"}},
		{"", nil},
	} {
		if got := slices.Collect(splitBPEWords(tc.text, true, 1, false)); !slices.Equal(got, tc.want) {
			t.Errorf("%q split into %q, want %q", tc.text, got, tc.want)
		}
	}
}

func TestQwen4BPEVocabularyLookup(t *testing.T) {
	b2u, _ := bytesToUnicode()
	var vocab, types []any
	for _, r := range b2u {
		vocab = append(vocab, string(r))
		types = append(types, int32(1))
	}
	const word, prefix, merged, special = 256, 257, 259, 260
	vocab = append(vocab, "word", "_id", "123", "ab", "marker", "ax")
	types = append(types, int32(1), int32(1), int32(1), int32(1), int32(3), int32(3))
	meta := map[string]any{
		ggufTokModel: "gpt2", ggufTokTokens: vocab, ggufTokTypes: types,
		"tokenizer.ggml.pre": "qwen4", "tokenizer.ggml.merges": []any{"a b", "a x"},
	}
	tokenizer, err := BPEFromGGUF(meta)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		text string
		ids  []int
	}{
		{"word_id", []int{word, prefix}},
		{"123", []int{'1', '2', '3'}},
		{"abc", []int{merged, 'c'}},
		{"marker", []int{'m', 'a', 'r', 'k', 'e', 'r'}},
		{"ax", []int{'a', 'x'}},
	} {
		if got := tokenizer.Encode(tc.text); !slices.Equal(got, tc.ids) || tokenizer.Decode(got) != tc.text {
			t.Fatalf("%q: got %v, want %v", tc.text, got, tc.ids)
		}
	}
	if got := tokenizer.EncodeSpecial("marker"); !slices.Equal(got, []int{special}) {
		t.Fatal(got)
	}
	data, err := tokenizer.ToJSON()
	if err != nil {
		t.Fatal(err)
	}
	reloaded, err := BPEFromJSON(data)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []string{"word_id", "abc", "marker", "ax", "123"} {
		if !slices.Equal(reloaded.Encode(s), tokenizer.Encode(s)) || !slices.Equal(reloaded.EncodeSpecial(s), tokenizer.EncodeSpecial(s)) {
			t.Fatalf("Qwen4 tokenizer JSON round trip changed %q", s)
		}
	}
	delete(meta, "tokenizer.ggml.pre")
	ordinary, err := BPEFromGGUF(meta)
	if err != nil {
		t.Fatal(err)
	}
	if got := ordinary.Encode("word"); !slices.Equal(got, []int{'w', 'o', 'r', 'd'}) {
		t.Fatalf("ordinary BPE changed: %v", got)
	}
}

func TestNewBPEOwnsDecodeVocabulary(t *testing.T) {
	vocab := []string{"a", "b"}
	tok, err := NewBPE(vocab, nil)
	if err != nil {
		t.Fatal(err)
	}
	vocab[0] = "changed"
	if got := tok.Decode([]int{-1, 0, 1, 2}); got != "ab" {
		t.Fatalf("Decode after input mutation = %q", got)
	}
}

func TestBPEOneBytePieces(t *testing.T) {
	vocab := make([]string, 256)
	for b, symbol := range bpeByteRunes {
		vocab[b] = string(symbol)
	}
	for _, qwen := range []bool{false, true} {
		tok, err := NewBPE(vocab, nil)
		if err != nil {
			t.Fatal(err)
		}
		if qwen {
			tok.pre = &bpeQwen4
		}
		for b := range 256 {
			got := tok.Encode(string([]byte{byte(b)}))
			if !slices.Equal(got, []int{b}) {
				t.Fatalf("qwen=%t byte=%02x: %v", qwen, b, got)
			}
		}
	}
	for _, opt := range [][]BPEOption{nil, {WithBPEUnkID(2)}} {
		tok, err := NewBPE([]string{"a", "a", "<unk>"}, nil, opt...)
		if err != nil {
			t.Fatal(err)
		}
		if got := tok.Encode("a"); !slices.Equal(got, []int{1}) {
			t.Fatalf("duplicate token: %v", got)
		}
		var want []int
		if len(opt) > 0 {
			want = []int{2}
		}
		if got := tok.Encode("b"); !slices.Equal(got, want) {
			t.Fatalf("missing byte: got %v, want %v", got, want)
		}
	}
}

func TestBPEDecodeAcrossVocabularyEntries(t *testing.T) {
	// U+0120 (Ġ) is a space in the byte alphabet. A vocabulary supplied
	// directly by the caller can split its two UTF-8 bytes between IDs.
	tok, err := NewBPE([]string{"A", "\xc4", "", "\xa0", "é", "界", "\xff", "!"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		ids  []int
		want string
	}{
		{nil, ""},
		{[]int{0}, "A"},
		{[]int{-1}, ""},
		{[]int{1}, ""},
		{[]int{1, 2, -1, 8, 3, 0}, " A"},
		{[]int{1, 0, 3, 6, 7}, "A!"},
		{[]int{0, 4, 5, 7, 1}, "A\xe9!"},
	} {
		if got := tok.Decode(tc.ids); got != tc.want {
			t.Errorf("Decode(%v) = %q, want %q", tc.ids, got, tc.want)
		}
	}
}

func TestQwen2Split(t *testing.T) {
	text := "foo_bar 123 e\u0301!\r\nGo"
	want := []string{"foo", "_bar", " ", "1", "2", "3", " e", "\u0301!\r\n", "Go"}
	if got := slices.Collect(splitBPEWords(text, false, 1, false)); !slices.Equal(got, want) {
		t.Errorf("%q split into %q, want %q", text, got, want)
	}
}

func TestQwen2BPEJSONRoundTrip(t *testing.T) {
	alphabet, _ := bytesToUnicode()
	vocab := make([]any, 0, len(alphabet)+2)
	for _, token := range alphabet {
		vocab = append(vocab, string(token))
	}
	vocab = append(vocab, "12", "123")
	original, err := BPEFromGGUF(map[string]any{
		ggufTokModel: "gpt2", ggufTokTokens: vocab,
		"tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.merges": []any{"1 2", "12 3"},
	})
	if err != nil {
		t.Fatal(err)
	}
	data, err := original.ToJSON()
	if err != nil {
		t.Fatal(err)
	}
	reloaded, err := BPEFromJSON(data)
	if err != nil {
		t.Fatal(err)
	}
	want := []int{'1', '2', '3'}
	if before, after := original.Encode("123"), reloaded.Encode("123"); !slices.Equal(before, want) || !slices.Equal(after, want) {
		t.Fatalf("Qwen2 segmentation changed across JSON round trip: %v → %v, want %v", before, after, want)
	}
}

func TestLFM2BPEGroupsDigitsAndPreservesSplitInJSON(t *testing.T) {
	alphabet, _ := bytesToUnicode()
	var vocab []any
	for _, piece := range alphabet {
		vocab = append(vocab, string(piece))
	}
	const threeDigits = 256
	vocab = append(vocab, "123")
	meta := map[string]any{
		ggufTokModel: "gpt2", ggufTokTokens: vocab, "tokenizer.ggml.pre": "lfm2",
		"tokenizer.ggml.merges": []any{"1 2"},
	}
	model, err := BPEFromGGUF(meta)
	if err != nil {
		t.Fatal(err)
	}
	saved, err := model.ToJSON()
	if err != nil {
		t.Fatal(err)
	}
	copy, err := BPEFromJSON(saved)
	if err != nil {
		t.Fatal(err)
	}
	for _, tokenizer := range []*BPETokenizer{model, copy} {
		if got := tokenizer.Encode("12345"); !slices.Equal(got, []int{threeDigits, '4', '5'}) {
			t.Fatalf("LFM2 digit groups: %v", got)
		}
	}
}

// Qwen3.5's tokenizer.json uses the Qwen4 split (combining marks count as
// letters) but keeps ignore_merges false. It must load as the qwen35 preset,
// not fall back to the GPT-2 split that cuts "_start" into "_" and "start",
// and keep that preset through ToJSON.
func TestQwen35BPEFromJSON(t *testing.T) {
	alphabet, _ := bytesToUnicode()
	vocab := map[string]int{}
	for _, token := range alphabet {
		vocab[string(token)] = len(vocab)
	}
	for _, piece := range []string{"_s", "_st"} {
		vocab[piece] = len(vocab)
	}
	split, err := json.Marshal(bpeSplitStage(true, 1))
	if err != nil {
		t.Fatal(err)
	}
	data := fmt.Appendf(nil, `{"model":{"type":"BPE","ignore_merges":false,"vocab":%s,"merges":["_ s","_s t"]},
		"pre_tokenizer":{"type":"Sequence","pretokenizers":[%s,{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]}}`,
		must(json.Marshal(vocab)), split)
	for _, stage := range []string{"tokenizer.json", "ToJSON"} {
		tok, err := BPEFromJSON(data)
		if err != nil {
			t.Fatal(err)
		}
		if tok.pre != &bpeQwen35 {
			t.Fatalf("%s: loaded preset %+v, want qwen35", stage, tok.pre)
		}
		if got, want := tok.Encode("_st"), []int{vocab["_st"]}; !slices.Equal(got, want) {
			t.Fatalf("%s: %q encoded as %v, want %v", stage, "_st", got, want)
		}
		if data, err = tok.ToJSON(); err != nil {
			t.Fatal(err)
		}
	}
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// BPEGGUFMetadataFromJSON must produce metadata that BPEFromGGUF loads into
// the same tokenizer, pad the vocabulary to the embedding size with unused
// entries, and classify added tokens as llama.cpp's converter does.
func TestBPEGGUFMetadataFromJSON(t *testing.T) {
	alphabet, _ := bytesToUnicode()
	vocab := map[string]int{}
	for _, token := range alphabet {
		vocab[string(token)] = len(vocab)
	}
	vocab["_s"], vocab["_st"] = len(vocab), len(vocab)+1
	split, err := json.Marshal(bpeSplitStage(true, 1))
	if err != nil {
		t.Fatal(err)
	}
	n := len(vocab)
	data := fmt.Appendf(nil, `{"model":{"type":"BPE","vocab":%s,"merges":[["_","s"],["_s","t"]]},
		"added_tokens":[{"id":%d,"content":"<|im_end|>","special":true},{"id":%d,"content":"<|fim_pad|>","special":false},
		{"id":%d,"content":"<tool_call>","special":false}],
		"pre_tokenizer":{"type":"Sequence","pretokenizers":[%s,{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}}`,
		must(json.Marshal(vocab)), n, n+1, n+2, split)
	meta, err := BPEGGUFMetadataFromJSON(data, n+5)
	if err != nil {
		t.Fatal(err)
	}
	tokens, types := meta[ggufTokTokens].([]any), meta["tokenizer.ggml.token_type"].([]any)
	if meta["tokenizer.ggml.pre"] != "qwen35" || len(tokens) != n+5 || len(types) != n+5 {
		t.Fatalf("pre %v, %d tokens, %d types; want qwen35 and %d", meta["tokenizer.ggml.pre"], len(tokens), len(types), n+5)
	}
	for id, want := range map[int]int32{0: 1, n: 3, n + 1: 3, n + 2: 4, n + 3: 5, n + 4: 5} {
		if types[id] != want {
			t.Errorf("token %d (%v) has type %v, want %d", id, tokens[id], types[id], want)
		}
	}
	if tokens[n+4] != fmt.Sprintf("[PAD%d]", n+4) {
		t.Errorf("padding token %v", tokens[n+4])
	}
	if merges := meta["tokenizer.ggml.merges"].([]any); !slices.Equal(merges, []any{"_ s", "_s t"}) {
		t.Errorf("merges %v", merges)
	}
	fromGGUF, err := BPEFromGGUF(meta)
	if err != nil {
		t.Fatal(err)
	}
	fromJSON, err := BPEFromJSON(data)
	if err != nil {
		t.Fatal(err)
	}
	for _, text := range []string{"_st", "\tcode_start", "x<|im_end|>y"} {
		if a, b := fromGGUF.Encode(text), fromJSON.Encode(text); !slices.Equal(a, b) {
			t.Errorf("%q: GGUF %v, JSON %v", text, a, b)
		}
	}
	if got := fromGGUF.Encode("_st"); !slices.Equal(got, []int{vocab["_st"]}) {
		t.Errorf("merges lost: %v", got)
	}
}
