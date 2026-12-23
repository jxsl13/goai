package nlp_test

import (
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// BenchmarkBPEGGUFEncode drives the GGUF byte-level BPE Encode over a substantial
// text so the per-piece merge loop — the O(L²) candidate scan that built a "left
// right" merge-key string per pair per iteration (T625 class) — dominates.
func BenchmarkBPEGGUFEncode(b *testing.B) {
	vocab := []string{"Ġ"} // Ġ, the byte-mapped leading space
	for c := 'a'; c <= 'z'; c++ {
		vocab = append(vocab, string(c))
	}
	vocab = append(vocab, "th", "he", "the", "in", "ing", "er", "an", "on", "at", "en", "re", "ed", "nd", "ou", "ea", "st", "ar", "nt")
	merges := []string{"t h", "h e", "th e", "i n", "in g", "e r", "a n", "o n", "a t", "e n", "r e", "e d", "n d", "o u", "e a", "s t", "a r", "n t"}
	tok, err := nlp.NewBPE(vocab, merges)
	if err != nil {
		b.Fatal(err)
	}
	text := strings.Repeat("the rain in spain remained on the ground and then rested ", 2000)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		_ = tok.Encode(text)
	}
}

// BenchmarkBPEGGUFDecode drives the GGUF byte-level BPE Decode (ids → byte-mapped
// symbols → raw bytes) over a large id sequence — the un-pre-sized builder + out
// buffer regime (T929).
func BenchmarkBPEGGUFDecode(b *testing.B) {
	vocab := []string{"Ġ"}
	for c := 'a'; c <= 'z'; c++ {
		vocab = append(vocab, string(c))
	}
	vocab = append(vocab, "th", "he", "the", "in", "ing", "er", "an", "on", "at", "en", "re", "ed", "nd", "ou", "ea", "st", "ar", "nt")
	merges := []string{"t h", "h e", "th e", "i n", "in g", "e r", "a n", "o n", "a t", "e n", "r e", "e d", "n d", "o u", "e a", "s t", "a r", "n t"}
	tok, err := nlp.NewBPE(vocab, merges)
	if err != nil {
		b.Fatal(err)
	}
	ids := tok.Encode(strings.Repeat("the rain in spain remained on the ground and then rested ", 2000))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		_ = tok.Decode(ids)
	}
}

// BenchmarkBPEGGUFCheckpoint separates building the vocabulary and merge
// indexes from encoding prompts with a trained tokenizer.
func BenchmarkBPEGGUFCheckpoint(b *testing.B) {
	path := os.Getenv("GOAI_BENCH_QWEN35_GGUF")
	if path == "" {
		b.Skip("set GOAI_BENCH_QWEN35_GGUF to a Qwen3.5 GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	tok, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("build", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := nlp.BPEFromGGUF(raw.Metadata); err != nil {
				b.Fatal(err)
			}
		}
	})
	for _, tc := range []struct{ name, text string }{
		{"code", "func main() { fmt.Println(\"hello, world!\") }\n// Profiling the default Qwen tokenizer on Apple M2 Pro.\n"},
		{"multilingual", "Überprüfe die Ausgabe des Modells. 你好，世界！ هل يمكنك مساعدتي؟ 日本語で説明してください。\n"},
		{"long", strings.Repeat("x", 257) + " 1234567890\n"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			text := strings.Repeat(tc.text, 64)
			b.ReportAllocs()
			b.SetBytes(int64(len(text)))
			for b.Loop() {
				tok.Encode(text)
			}
		})
	}
}
