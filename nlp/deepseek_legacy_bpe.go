package nlp

import (
	"iter"
	"regexp"
)

// DeepSeek V2's byte-level profile applies these partitions in sequence.
// The letter ranges come from llama.cpp's DEEPSEEK_LLM profile (MIT).
// https://github.com/ggml-org/llama.cpp/blob/d6d4bb970bfc78caa05259f73641d686e9ab1afc/src/llama-vocab.cpp
var deepSeekLegacyPatterns = [...]*regexp.Regexp{
	regexp.MustCompile(`[\r\n]`),
	regexp.MustCompile(`[\t-\r \x{85}\p{Z}]?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+`),
	regexp.MustCompile(`[\t-\r \x{85}\p{Z}]?[!-/:-~！-／：-～‘-‟　-。]+`),
	regexp.MustCompile(`[\t-\r \x{85}\p{Z}]+$`),
	regexp.MustCompile(`[一-龥ࠀ-一가-퟿]+`),
	regexp.MustCompile(`\p{N}+`),
}

func splitDeepSeekLegacy(text string) iter.Seq[string] {
	return func(yield func(string) bool) {
		deepSeekLegacyPartition(text, deepSeekLegacyPatterns[:], yield)
	}
}

func deepSeekLegacyPartition(text string, patterns []*regexp.Regexp, yield func(string) bool) bool {
	if text == "" {
		return true
	}
	if len(patterns) == 0 {
		return yield(text)
	}
	for len(text) > 0 {
		match := patterns[0].FindStringIndex(text)
		if match == nil {
			return deepSeekLegacyPartition(text, patterns[1:], yield)
		}
		if !deepSeekLegacyPartition(text[:match[0]], patterns[1:], yield) ||
			!deepSeekLegacyPartition(text[match[0]:match[1]], patterns[1:], yield) {
			return false
		}
		text = text[match[1]:]
	}
	return true
}
