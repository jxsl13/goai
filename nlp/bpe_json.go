package nlp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// HuggingFace tokenizer.json interop for byte-level BPE (the "model":{"type":"BPE"} form
// used by GPT-2, Llama-3, Qwen, Mistral). Definitional source: the tokenizers library
// schema — verified by round-trip + fuzz (§V15). Only the BPE model core (vocab + merges,
// plus any added_tokens) and the Qwen4 compatibility pre-tokenizer are read.
// Other preprocessing rules retain the default byte-level GPT-2 behavior.

// hfTokJSON is the minimal tokenizer.json shape needed to rebuild a byte-level BPE.
type hfTokJSON struct {
	Model struct {
		Type         string          `json:"type"`
		IgnoreMerges bool            `json:"ignore_merges,omitempty"`
		Vocab        map[string]int  `json:"vocab"`  // byte-mapped token → id
		Merges       json.RawMessage `json:"merges"` // ["l r", …] or [["l","r"], …]
	} `json:"model"`
	AddedTokens  []addedToken    `json:"added_tokens"`
	PreTokenizer json.RawMessage `json:"pre_tokenizer,omitempty"`
	Decoder      json.RawMessage `json:"decoder,omitempty"`
}

// parseMerges accepts both tokenizer.json merge encodings: a list of "left right" strings
// (classic) or a list of ["left","right"] pairs (newer tokenizers), returning "l r" form.
func parseMerges(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	// A nested array cannot decode into []string. Avoid walking every
	// pair once to report a type mismatch and again to read the values.
	if raw[0] != '[' || !bytes.HasPrefix(bytes.TrimSpace(raw[1:]), []byte("[")) {
		var asStrings []string
		if err := json.Unmarshal(raw, &asStrings); err == nil {
			return asStrings, nil
		}
	}
	var asPairs [][]string
	if err := json.Unmarshal(raw, &asPairs); err != nil {
		return nil, fmt.Errorf("nlp: BPE merges must be []string or [][2]string: %w", err)
	}
	out := make([]string, len(asPairs))
	for i, p := range asPairs {
		if len(p) != 2 {
			return nil, fmt.Errorf("nlp: BPE merge %d has %d elements, want 2", i, len(p))
		}
		out[i] = p[0] + " " + p[1]
	}
	return out, nil
}

type parsedBPEJSON struct {
	hfTokJSON
	size   int
	merges []string
}

// parseBPEJSON validates the shared inputs before either caller allocates
// an ID-indexed table. Only BPEFromJSON needs the runtime lookup indexes.
func parseBPEJSON(data []byte) (*parsedBPEJSON, error) {
	var tj hfTokJSON
	if err := json.Unmarshal(data, &tj); err != nil {
		return nil, fmt.Errorf("nlp: parse tokenizer.json: %w", err)
	}
	if tj.Model.Type != "" && tj.Model.Type != "BPE" {
		return nil, fmt.Errorf("nlp: tokenizer.json model.type=%q, want BPE", tj.Model.Type)
	}
	// place each token at its id; added_tokens (special tokens) share the id space.
	maxID := -1
	for _, id := range tj.Model.Vocab {
		if id > maxID {
			maxID = id
		}
	}
	for _, a := range tj.AddedTokens {
		if a.ID > maxID {
			maxID = a.ID
		}
	}
	if maxID < 0 {
		return nil, fmt.Errorf("nlp: tokenizer.json has an empty vocabulary")
	}
	// hostile-input guard (§B47): the vocab slice is indexed by id, so an
	// implausibly large id (fuzz found 1e13) would allocate terabytes. Real
	// tokenizers have near-dense ids; allow generous slack, reject the rest.
	if nTok := len(tj.Model.Vocab) + len(tj.AddedTokens); maxID >= 4*nTok+1024 {
		return nil, fmt.Errorf("nlp: tokenizer.json max token id %d implausible for %d tokens", maxID, nTok)
	}
	merges, err := parseMerges(tj.Model.Merges)
	if err != nil {
		return nil, err
	}
	return &parsedBPEJSON{hfTokJSON: tj, size: maxID + 1, merges: merges}, nil
}

func (tj *hfTokJSON) preset() *bpePreset {
	switch {
	case tj.Model.IgnoreMerges && matchesBPESplit(tj.PreTokenizer, bpeSplitStage(false, 3)):
		return &bpeLlama3
	case !tj.Model.IgnoreMerges && matchesBPESplit(tj.PreTokenizer, bpeSplitStage(false, 1)):
		return &bpeQwen2
	case tj.Model.IgnoreMerges && matchesBPESplit(tj.PreTokenizer, bpeSplitStage(true, 1)):
		return &bpeQwen4
	case !tj.Model.IgnoreMerges && matchesBPESplit(tj.PreTokenizer, bpeSplitStage(true, 1)):
		return &bpeQwen35
	}
	return nil
}

// BPEFromJSON builds a byte-level BPETokenizer from HuggingFace tokenizer.json bytes. It
// errors on invalid JSON, a non-BPE model type, or an empty vocabulary.
func BPEFromJSON(data []byte, opts ...BPEOption) (*BPETokenizer, error) {
	tj, err := parseBPEJSON(data)
	if err != nil {
		return nil, err
	}
	vocab := make([]string, tj.size)
	for tok, id := range tj.Model.Vocab {
		if id >= 0 {
			vocab[id] = tok
		}
	}
	for _, a := range tj.AddedTokens {
		if a.ID >= 0 {
			vocab[a.ID] = a.Content
		}
	}
	t, err := newBPE(vocab, len(tj.merges), func(i int) string { return tj.merges[i] }, opts...)
	if err != nil {
		return nil, err
	}
	if pre := tj.preset(); pre != nil {
		t.pre = pre
	}
	t.addSpecialTokens(addedTokenSpecials(tj.AddedTokens), addedTokenOrdinary(tj.AddedTokens))
	return t, nil
}

// addedTokenSpecials turns a tokenizer.json added_tokens list into the EncodeSpecial
// marker set (§B60). ALL added tokens are taken, not only those flagged "special":
// HuggingFace's AddedVocabulary pre-splits on every added token, and its
// encode_special_tokens flag filters only the special-flagged subset. Plain Encode is
// unaffected either way — it treats every marker as literal text.
func addedTokenSpecials(added []addedToken) map[string]int {
	out := make(map[string]int, len(added))
	for _, a := range added {
		if a.Content != "" && a.ID >= 0 {
			out[a.Content] = a.ID
		}
	}
	return out
}

// addedTokenOrdinary returns the added tokens not flagged "special": they are
// pre-split like the others but are ordinary words, like GGUF's USER_DEFINED,
// not control markers.
func addedTokenOrdinary(added []addedToken) map[string]bool {
	out := make(map[string]bool)
	for _, a := range added {
		if !a.Special && a.Content != "" {
			out[a.Content] = true
		}
	}
	return out
}

// addedToken is one tokenizer.json added_tokens entry. Special records HF's "special"
// flag; it is retained for provenance (BOS/EOS/PAD vs. an ordinary added word) even
// though the pre-split takes both kinds.
type addedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	Special    bool   `json:"special"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Normalized bool   `json:"normalized"`
}

// ToJSON serializes the tokenizer to the minimal HuggingFace tokenizer.json BPE form
// (model.type "BPE" with vocab and merges), so BPEFromJSON(t.ToJSON()) round-trips it.
func (t *BPETokenizer) ToJSON() ([]byte, error) {
	var out hfTokJSON
	out.Model.Type = "BPE"
	out.Model.Vocab = t.vocab
	if t.pre == &bpeLlama3 || t.pre == &bpeQwen2 || t.pre == &bpeQwen35 || t.pre == &bpeQwen4 {
		out.AddedTokens = make([]addedToken, 0, len(t.specials.byText))
		out.Model.IgnoreMerges = t.pre.wholePiece
		numbers := 1
		if t.pre == &bpeLlama3 {
			numbers = 3
		}
		pre, err := json.Marshal(struct {
			Type   string `json:"type"`
			Stages []any  `json:"pretokenizers"`
		}{"Sequence", []any{bpeSplitStage(t.pre == &bpeQwen35 || t.pre == &bpeQwen4, numbers), hfByteLevel{Type: "ByteLevel"}}})
		if err != nil {
			return nil, err
		}
		out.PreTokenizer = pre
		out.Decoder, err = json.Marshal(hfByteLevel{Type: "ByteLevel"})
		if err != nil {
			return nil, err
		}
		for marker, id := range t.specials.byText {
			out.AddedTokens = append(out.AddedTokens, addedToken{ID: id, Content: marker, Special: true})
		}
		sort.Slice(out.AddedTokens, func(i, j int) bool {
			a, b := out.AddedTokens[i], out.AddedTokens[j]
			if a.ID == b.ID {
				return a.Content < b.Content
			}
			return a.ID < b.ID
		})
	}
	mj, err := json.Marshal(t.merges.ordered())
	if err != nil {
		return nil, err
	}
	out.Model.Merges = mj
	return json.Marshal(out)
}

type hfByteLevel struct {
	Type           string `json:"type"`
	AddPrefixSpace bool   `json:"add_prefix_space"`
	TrimOffsets    bool   `json:"trim_offsets"`
	UseRegex       bool   `json:"use_regex"`
}

type hfSplit struct {
	Type    string `json:"type"`
	Pattern struct {
		Regex string `json:"Regex"`
	} `json:"pattern"`
	Behavior string `json:"behavior"`
	Invert   bool   `json:"invert"`
}

func bpeSplitStage(marksAsLetters bool, numbers int) hfSplit {
	s := hfSplit{Type: "Split", Behavior: "Isolated"}
	s.Pattern.Regex = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	if !marksAsLetters {
		s.Pattern.Regex = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	}
	if numbers == 3 {
		s.Pattern.Regex = strings.Replace(s.Pattern.Regex, `|\p{N}|`, `|\p{N}{1,3}|`, 1)
	}
	return s
}

func matchesBPESplit(raw json.RawMessage, want hfSplit) bool {
	var sequence struct {
		Type   string            `json:"type"`
		Stages []json.RawMessage `json:"pretokenizers"`
	}
	if json.Unmarshal(raw, &sequence) != nil || sequence.Type != "Sequence" || len(sequence.Stages) != 2 {
		return false
	}
	var split hfSplit
	if json.Unmarshal(sequence.Stages[0], &split) != nil || split != want {
		return false
	}
	// The Hugging Face ByteLevel defaults enable both preprocessing options.
	level := hfByteLevel{AddPrefixSpace: true, UseRegex: true}
	return json.Unmarshal(sequence.Stages[1], &level) == nil && level.Type == "ByteLevel" && !level.AddPrefixSpace && !level.UseRegex
}

// BPEGGUFMetadataFromJSON converts a byte-level BPE tokenizer.json into the
// tokenizer.ggml.* metadata that [BPEFromGGUF] reads, so a checkpoint that ships
// tokenizer.json (such as an MLX folder) can take the GGUF loading path.
//
// The token list has at least vocabSize entries: ids the file does not define
// become "[PAD<id>]" with type 5 (unused), as llama.cpp's converter writes them
// for models whose embedding has more rows than the tokenizer. Like that
// converter, added tokens get type 3 (control) when flagged special or when
// they look special ("<|…|>", "<｜…｜>", "<pad>", "<unused…>" and a few more), other added
// tokens type 4 (user-defined), and the rest type 1. Control tokens are only
// parsed from trusted text, so this classification matters. The pre-tokenizer name is the GGUF name
// of the preset BPEFromJSON recognizes, "default" when it recognizes none.
func BPEGGUFMetadataFromJSON(data []byte, vocabSize int) (map[string]any, error) {
	tj, err := parseBPEJSON(data)
	if err != nil {
		return nil, err
	}
	n := max(tj.size, vocabSize)
	tokens, types := make([]any, n), make([]any, n)
	for text, id := range tj.Model.Vocab {
		if id >= 0 {
			tokens[id], types[id] = text, int32(1)
		}
	}
	for _, a := range tj.AddedTokens {
		if a.ID < 0 {
			continue
		}
		tokens[a.ID], types[a.ID] = a.Content, int32(4)
		if a.Special || addedTokenLooksSpecial(a.Content) {
			types[a.ID] = int32(3)
		}
	}
	for id, token := range tokens {
		if token == nil {
			tokens[id], types[id] = fmt.Sprintf("[PAD%d]", id), int32(5)
		}
	}
	pre := "default"
	switch tj.preset() {
	case &bpeLlama3:
		pre = "llama-bpe"
	case &bpeQwen2:
		pre = "qwen2"
	case &bpeQwen35:
		pre = "qwen35"
	case &bpeQwen4:
		pre = "qwen4"
	}
	list := make([]any, len(tj.merges))
	for i, m := range tj.merges {
		list[i] = m
	}
	return map[string]any{
		ggufTokModel:                "gpt2",
		"tokenizer.ggml.pre":        pre,
		ggufTokTokens:               tokens,
		"tokenizer.ggml.token_type": types,
		"tokenizer.ggml.merges":     list,
	}, nil
}

// addedTokenLooksSpecial follows does_token_look_special in llama.cpp's
// gguf-py vocabulary code.
func addedTokenLooksSpecial(text string) bool {
	switch text {
	case "<pad>", "<mask>", "<2mass>", "[@BOS@]":
		return true
	}
	return strings.HasPrefix(text, "<|") && strings.HasSuffix(text, "|>") ||
		strings.HasPrefix(text, "<｜") && strings.HasSuffix(text, "｜>") ||
		strings.HasPrefix(text, "<unused") && strings.HasSuffix(text, ">")
}
