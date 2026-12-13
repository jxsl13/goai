package nlp

import (
	"iter"
	"unicode"
	"unicode/utf8"
)

// Qwen4 groups combining marks with letters and gives each number code point
// its own piece. Punctuation runs can absorb following CR/LF characters.
func qwen4SplitSeq(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		for len(text) > 0 {
			n := qwen4PieceLen(text)
			if !yield(text[:n]) {
				return
			}
			text = text[n:]
		}
	}
}

func qwen4WordRune(r rune) bool {
	return isLetterR(r) || (r >= utf8.RuneSelf && unicode.IsMark(r))
}

func qwen4PieceLen(s string) int {
	if n := bpeFoldedContraction(s); n != 0 {
		return n
	}

	first, size := utf8.DecodeRuneInString(s)
	if isNumberR(first) {
		return size
	}
	if first != '\r' && first != '\n' {
		next, _ := utf8.DecodeRuneInString(s[size:])
		if qwen4WordRune(first) || qwen4WordRune(next) {
			end := size
			for end < len(s) {
				if b := s[end]; b < utf8.RuneSelf {
					if !isLetterR(rune(b)) {
						break
					}
					end++
					continue
				}
				r, n := utf8.DecodeRuneInString(s[end:])
				if !qwen4WordRune(r) {
					break
				}
				end += n
			}
			return end
		}
	}

	return bpeSymbolSpacePiece(s, first, size, false)
}

func bpeFoldedContraction(s string) int {
	if len(s) >= 2 && s[0] == '\'' {
		c := s[1] | 0x20
		switch c {
		case 's', 't', 'm', 'd':
			return 2
		case 'r', 'v', 'l':
			if len(s) >= 3 && ((c == 'l' && s[2]|0x20 == 'l') || (c != 'l' && s[2]|0x20 == 'e')) {
				return 3
			}
		}
	}

	return 0
}

func bpeSymbolSpacePiece(s string, first rune, size int, inkling bool) int {
	// A single ASCII space can prefix a run of symbols.
	end := 0
	if first == ' ' {
		end = size
	}
	start := end
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if isSpaceR(r) || isLetterR(r) || isNumberR(r) || !inkling && qwen4WordRune(r) {
			break
		}
		end += n
	}
	if end > start {
		for end < len(s) && (s[end] == '\n' || s[end] == '\r' || inkling && s[end] == '/') {
			end++
		}
		return end
	}

	// A whitespace run ends at its last newline. In a horizontal run before
	// more text the final space may instead prefix the following piece.
	end = 0
	last, newline := 0, 0
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if !isSpaceR(r) {
			break
		}
		last = end
		end += n
		if r == '\r' || r == '\n' {
			newline = end
		}
	}
	if newline > 0 {
		return newline
	}
	if end < len(s) && last > 0 {
		return last
	}
	return end
}
