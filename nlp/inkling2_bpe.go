package nlp

import (
	"iter"
	"unicode/utf8"
)

func inkling2SplitSeq(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		for len(text) > 0 {
			n := inkling2PieceLen(text)
			if !yield(text[:n]) {
				return
			}
			text = text[n:]
		}
	}
}

// Inkling uses the GPT-4o boundaries from llama.cpp: case-aware words,
// word-final contractions, digit groups of three, and symbol runs with slashes.
func inkling2PieceLen(text string) int {
	first, size := utf8.DecodeRuneInString(text)
	if isNumberR(first) {
		n := size
		for i := 1; i < 3 && n < len(text); i++ {
			r, width := utf8.DecodeRuneInString(text[n:])
			if !isNumberR(r) {
				break
			}
			n += width
		}
		return n
	}
	if first != '\r' && first != '\n' && !isLetterR(first) {
		if end := inkling2WordLen(text[size:]); end > 0 {
			n := size + end
			return n + bpeFoldedContraction(text[n:])
		}
	}
	if n := inkling2WordLen(text); n > 0 {
		return n + bpeFoldedContraction(text[n:])
	}
	return bpeSymbolSpacePiece(text, first, size, false, true)
}

// The first word alternative consumes non-lowercase letters and marks, then
// requires at least one non-uppercase letter or mark. If the second run is
// empty, the first can give up its last neutral rune. Otherwise the fallback
// consumes an uppercase-only run. The reference's case gates use ASCII ranges.
func inkling2WordLen(text string) int {
	upper, neutralEnd := 0, 0
	for upper < len(text) {
		r, size := utf8.DecodeRuneInString(text[upper:])
		if !bpeWordRune(r, true) || 'a' <= r && r <= 'z' {
			break
		}
		upper += size
		if r < 'A' || r > 'Z' {
			neutralEnd = upper
		}
	}
	lower := upper
	for lower < len(text) {
		r, size := utf8.DecodeRuneInString(text[lower:])
		if !bpeWordRune(r, true) || 'A' <= r && r <= 'Z' {
			break
		}
		lower += size
	}
	if lower > upper {
		return lower
	}
	if neutralEnd > 0 {
		return neutralEnd
	}
	return upper
}
