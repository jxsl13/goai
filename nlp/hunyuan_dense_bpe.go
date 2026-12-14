package nlp

import (
	"iter"
	"unicode"
	"unicode/utf8"
)

// Hunyuan Dense and Spark first isolate numbers and CJK spans. Spark's
// last numeric pass leaves each digit separate.
func splitHunyuanDense(text string, spark bool) iter.Seq[string] {
	return func(yield func(string) bool) {
		start := 0
		for i := 0; i < len(text); {
			r, size := utf8.DecodeRuneInString(text[i:])
			number, cjk := isNumberR(r), hunyuanCJK(r)
			if !number && !cjk {
				i += size
				continue
			}
			if !hunyuanDenseWords(text[start:i], spark, yield) {
				return
			}
			end := i + size
			for n := 1; end < len(text) && (!number || !spark && n < 3); n++ {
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
		hunyuanDenseWords(text[start:], spark, yield)
	}
}

func hunyuanCJK(r rune) bool {
	return r >= 0x4e00 && r <= 0x9fa5 || r >= 0x3040 && r <= 0x309f || r >= 0x30a0 && r <= 0x30ff
}

func hunyuanASCIIWord(b byte) bool {
	return b|0x20 >= 'a' && b|0x20 <= 'z'
}

func hunyuanDenseWords(text string, spark bool, yield func(string) bool) bool {
	for len(text) > 0 {
		width := hunyuanDenseWordWidth(text, spark)
		if !yield(text[:width]) {
			return false
		}
		text = text[width:]
	}
	return true
}

func hunyuanDenseWordWidth(s string, spark bool) int {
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
	if spark {
		return sparkSymbolSpacePiece(s, first, size)
	}
	if isSpaceR(first) || unicode.IsPunct(first) || unicode.IsSymbol(first) {
		return bpeSymbolSpacePiece(s, first, size, true, false)
	}
	return size
}

func sparkSymbolSpacePiece(s string, first rune, size int) int {
	end := 0
	if first == ' ' {
		end = size
	}
	start := end
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if !unicode.IsPunct(r) && !unicode.IsSymbol(r) {
			break
		}
		end += n
	}
	if end > start {
		return end
	}
	if first == '\r' || first == '\n' || !isSpaceR(first) {
		return size
	}
	end, last := 0, 0
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if !isSpaceR(r) {
			break
		}
		last, end = end, end+n
	}
	if end < len(s) && last > 0 {
		return last
	}
	return end
}
