package nlp

import (
	"iter"
	"unicode/utf8"
)

func splitCaseAwareBPE(text string, numbers int, contractions bool) iter.Seq[string] {
	return func(yield func(string) bool) {
		for len(text) > 0 {
			n := caseAwareBPEPieceLen(text, numbers, contractions)
			if !yield(text[:n]) {
				return
			}
			text = text[n:]
		}
	}
}

// GPT-4o and Tekken share the case-aware word and symbol rules. Their
// number widths and treatment of contractions differ.
func caseAwareBPEPieceLen(text string, numbers int, contractions bool) int {
	first, size := utf8.DecodeRuneInString(text)
	if isNumberR(first) {
		n := size
		for i := 1; i < numbers && n < len(text); i++ {
			r, width := utf8.DecodeRuneInString(text[n:])
			if !isNumberR(r) {
				break
			}
			n += width
		}
		return n
	}
	if first != '\r' && first != '\n' && !isLetterR(first) {
		if end := caseAwareBPEWordLen(text[size:]); end > 0 {
			n := size + end
			if contractions {
				return n + bpeFoldedContraction(text[n:])
			}
			return n
		}
	}
	if n := caseAwareBPEWordLen(text); n > 0 {
		if contractions {
			return n + bpeFoldedContraction(text[n:])
		}
		return n
	}
	return bpeSymbolSpacePiece(text, first, size, false, true)
}

// The first word alternative consumes non-lowercase letters and marks, then
// requires at least one non-uppercase letter or mark. If the second run is
// empty, the first can give up its last neutral rune. Otherwise the fallback
// consumes an uppercase-only run. The reference's case gates use ASCII ranges.
func caseAwareBPEWordLen(text string) int {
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
