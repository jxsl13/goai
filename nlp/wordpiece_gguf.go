package nlp

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

type wordPieceNormalizer struct {
	lowercase, stripAccents bool
}

// WordPieceFromGGUF loads the WordPiece vocabulary and basic pre-tokenizer
// of a GGUF BERT checkpoint. Encode accepts untrusted text without interpreting
// control markers. Use EncodeSpecial for model framing assembled by the caller.
func WordPieceFromGGUF(meta map[string]any) (*WordPiece, error) {
	if value := meta[ggufTokModel]; value != "bert" {
		return nil, fmt.Errorf("nlp: GGUF tokenizer %v is not BERT WordPiece", value)
	}
	values, ok := meta[ggufTokTokens].([]any)
	if !ok || len(values) == 0 {
		return nil, fmt.Errorf("nlp: GGUF %s missing or empty", ggufTokTokens)
	}
	vocab := make([]string, len(values))
	for i, value := range values {
		piece, ok := value.(string)
		if !ok || piece == "" {
			return nil, fmt.Errorf("nlp: invalid BERT GGUF token %d", i)
		}
		vocab[i] = piece
	}
	var opts []WordPieceOption
	if unk, ok := ggufTokenID(meta[ggufTokUnkID]); ok {
		opts = append(opts, WithWordPieceUnk(unk))
	}
	w, err := NewWordPiece(vocab, opts...)
	if err != nil {
		return nil, err
	}
	w.wordStart = "▁"
	w.startNode, w.hasStart = w.trie.descend(0, w.wordStart)
	if !w.hasStart {
		return nil, fmt.Errorf("nlp: BERT GGUF vocabulary has no word-start pieces")
	}
	w.continuation, w.contNode, w.hasCont = "", 0, true

	lowercase, ok := meta["tokenizer.ggml.normalizer.lowercase"].(bool)
	if !ok {
		lowercase = true
	}
	strip, ok := meta["tokenizer.ggml.normalizer.strip_accents"].(bool)
	if !ok {
		strip = lowercase
	}
	w.basic = &wordPieceNormalizer{lowercase, strip}
	w.AddSpecialTokens(ggufSpecials(meta, vocab))
	return w, nil
}

func (n wordPieceNormalizer) normalize(text string) string {
	var out strings.Builder
	out.Grow(len(text))
	for _, c := range text {
		switch {
		case unicode.IsSpace(c):
			out.WriteByte(' ')
			continue
		case c == utf8.RuneError || unicode.IsControl(c) || unicode.Is(unicode.Cf, c):
			continue
		}
		if n.stripAccents {
			c = canonicalInitial(c)
			if unicode.IsMark(c) {
				continue
			}
		}
		if n.lowercase {
			c = unicode.ToLower(c)
		}
		split := unicode.IsPunct(c) || (c < 0x7f && unicode.IsSymbol(c)) || wordPieceHan(c)
		if split {
			out.WriteByte(' ')
		}
		out.WriteRune(c)
		if split {
			out.WriteByte(' ')
		}
	}
	return out.String()
}

func wordPieceHan(c rune) bool {
	return 0x4e00 <= c && c <= 0x9fff || 0x3400 <= c && c <= 0x4dbf ||
		0x20000 <= c && c <= 0x2a6df || 0x2a700 <= c && c <= 0x2b73f ||
		0x2b740 <= c && c <= 0x2b81f || 0x2b920 <= c && c <= 0x2ceaf ||
		0xf900 <= c && c <= 0xfaff || 0x2f800 <= c && c <= 0x2fa1f
}
