package nlp

import (
	"iter"
	"unicode"
	"unicode/utf8"
)

// Hunyuan Dense splits number groups and CJK runs before applying its word
// rules. A word after ASCII punctuation consumes only ASCII letters.
func hunyuanDenseSplitSeq(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		start := 0
		for i := 0; i < len(text); {
			r, size := utf8.DecodeRuneInString(text[i:])
			number, cjk := isNumberR(r), hunyuanCJK(r)
			if !number && !cjk {
				i += size
				continue
			}
			if !hunyuanDenseWords(text[start:i], yield) {
				return
			}
			end := i + size
			for n := 1; end < len(text) && (!number || n < 3); n++ {
				next, width := utf8.DecodeRuneInString(text[end:])
				if number && !isNumberR(next) || cjk && !hunyuanCJK(next) {
					break
				}
				end += width
			}
			if !yield(text[i:end]) {
				return
			}
			start, i = end, end
		}
		hunyuanDenseWords(text[start:], yield)
	}
}

func hunyuanCJK(r rune) bool {
	return r >= 0x4e00 && r <= 0x9fa5 || r >= 0x3040 && r <= 0x309f || r >= 0x30a0 && r <= 0x30ff
}

func hunyuanASCIIWord(b byte) bool {
	return b|0x20 >= 'a' && b|0x20 <= 'z'
}

func hunyuanDenseWords(text string, yield func(string) bool) bool {
	for len(text) > 0 {
		width := hunyuanDenseWordWidth(text)
		if !yield(text[:width]) {
			return false
		}
		text = text[width:]
	}
	return true
}

func hunyuanDenseWordWidth(s string) int {
	first, size := utf8.DecodeRuneInString(s)
	if first >= '!' && first <= '~' && !hunyuanASCIIWord(byte(first)) && !isNumberR(first) &&
		len(s) > 1 && hunyuanASCIIWord(s[1]) {
		end := 2
		for end < len(s) && hunyuanASCIIWord(s[end]) {
			end++
		}
		return end
	}
	next, _ := utf8.DecodeRuneInString(s[size:])
	if bpeWordRune(first, true) ||
		first != '\r' && first != '\n' && !unicode.IsPunct(first) && !unicode.IsSymbol(first) && bpeWordRune(next, true) {
		end := size
		for end < len(s) {
			r, n := utf8.DecodeRuneInString(s[end:])
			if !bpeWordRune(r, true) {
				break
			}
			end += n
		}
		return end
	}
	if isSpaceR(first) || unicode.IsPunct(first) || unicode.IsSymbol(first) {
		return bpeSymbolSpacePiece(s, first, size, true, false)
	}
	return size
}
