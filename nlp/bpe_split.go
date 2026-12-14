package nlp

import (
	"iter"
	"unicode"
	"unicode/utf8"
)

// splitBPEWords streams the Llama 3 and Qwen byte-level pre-tokenizers.
// The presets differ in the size of number groups and handling of marks.
func splitBPEWords(text string, marksAsLetters bool, numbers int, joiners bool) iter.Seq[string] {
	return func(yield func(string) bool) {
		for len(text) > 0 {
			n := bpePieceLen(text, marksAsLetters, numbers, joiners)
			if !yield(text[:n]) {
				return
			}
			text = text[n:]
		}
	}
}

func bpeWordRune(r rune, marksAsLetters bool) bool {
	return isLetterR(r) || (marksAsLetters && r >= utf8.RuneSelf && unicode.IsMark(r))
}

func bpePieceLen(s string, marksAsLetters bool, numbers int, joiners bool) int {
	if n := bpeFoldedContraction(s); n != 0 {
		return n
	}

	first, size := utf8.DecodeRuneInString(s)
	if isNumberR(first) {
		end := size
		for i := 1; i < numbers && end < len(s); i++ {
			chr, n := utf8.DecodeRuneInString(s[end:])
			if !isNumberR(chr) {
				break
			}
			end += n
		}
		return end
	}
	if first != '\r' && first != '\n' {
		next, _ := utf8.DecodeRuneInString(s[size:])
		if bpeWordRune(first, marksAsLetters) || bpeWordRune(next, marksAsLetters) || joiners && (bpeJoiner(first) || bpeJoiner(next)) {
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
				if !bpeWordRune(r, marksAsLetters) && !(joiners && bpeJoiner(r)) {
					break
				}
				end += n
			}
			return end
		}
	}

	return bpeSymbolSpacePiece(s, first, size, marksAsLetters && !joiners, false)
}

func bpeJoiner(r rune) bool { return r == '\u200c' || r == '\u200d' }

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

func bpeSymbolSpacePiece(s string, first rune, size int, marksAsLetters, slashInSuffix bool) int {
	// A single ASCII space can prefix a run of symbols.
	end := 0
	if first == ' ' {
		end = size
	}
	start := end
	for end < len(s) {
		r, n := utf8.DecodeRuneInString(s[end:])
		if isSpaceR(r) || isNumberR(r) || bpeWordRune(r, marksAsLetters) {
			break
		}
		end += n
	}
	if end > start {
		for end < len(s) && (s[end] == '\n' || s[end] == '\r' || slashInSuffix && s[end] == '/') {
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

// SmolLM isolates each number before applying the GPT-2 word rules.
func splitGPT2SingleDigits(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		start := 0
		for i, r := range text {
			if !isNumberR(r) {
				continue
			}
			for piece := range gpt2SplitSeq(text[start:i]) {
				if !yield(piece) {
					return
				}
			}
			start = i + utf8.RuneLen(r)
			if !yield(text[i:start]) {
				return
			}
		}
		for piece := range gpt2SplitSeq(text[start:]) {
			if !yield(piece) {
				return
			}
		}
	}
}
