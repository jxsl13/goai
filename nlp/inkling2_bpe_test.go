package nlp

import (
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
)

func TestInkling2PreTokenizer(t *testing.T) {
	for _, tc := range []struct {
		text string
		want []string
	}{
		{" don't THEY'RE lowercaseUpper 1234567", []string{" don't", " THEY'RE", " lowercase", "Upper", " ", "123", "456", "7"}},
		{" \t\r\n!///\n\t  猫cafe\u0301", []string{" \t\r\n", "!///\n", "\t ", " 猫cafe\u0301"}},
		{" \t", []string{" \t"}},
	} {
		got := slices.Collect(splitCaseAwareBPE(tc.text, 3, true))
		if !slices.Equal(got, tc.want) {
			t.Errorf("%q splits into %q, want %q", tc.text, got, tc.want)
		}
	}
	tokenizer, err := BPEFromGGUF(map[string]any{
		"tokenizer.ggml.pre": "inkling2", "tokenizer.ggml.model": "gpt2",
		"tokenizer.ggml.tokens": []any{"a", "b", "ab", "d", "o", "n", "'", "t", "don't"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := tokenizer.Encode("don't"); !slices.Equal(got, []int{8}) {
		t.Fatalf("whole-piece override returned %v", got)
	}
}

func TestInkling2CheckpointTokenizer(t *testing.T) {
	path := os.Getenv("GOAI_TEST_INKLING2_GGUF")
	if path == "" {
		t.Skip("set GOAI_TEST_INKLING2_GGUF to the pinned Inkling checkpoint or its metadata-only GGUF")
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tokenizer, err := BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	// Captured from llama.cpp b13171 without BOS on the checkpoint in the performance notes.
	for _, tc := range []struct {
		text string
		want []int
	}{
		{"Write a Go function that returns the larger of two integers.", []int{3711, 149878, 151499, 150131, 149890, 153939, 149876, 153753, 149879, 150103, 161002, 13}},
		{"func httpServerURL() string { return \"/api/v2\" }", []int{50162, 150510, 52861, 145912, 68078, 150379, 196983, 150583, 196980, 14, 38834, 14, 85, 17, 1, 196991}},
		{"漢字とひらがな हिन्दी नमस्ते العربية", []int{7570, 17423, 6080, 2370, 5923, 6109, 6082, 220, 117266, 163574, 168984}},
		{"  \r\n!///\n\t 123456789", []int{149859, 68247, 0, 69984, 198, 197, 220, 70904, 81554, 91927}},
	} {
		if got := tokenizer.Encode(tc.text); !slices.Equal(got, tc.want) {
			t.Errorf("%q encodes as %v, want %v", tc.text, got, tc.want)
		}
	}
}

func TestTekkenSplitterKeepsSingleDigitsAndSeparateContraction(t *testing.T) {
	text := " don't 123 YES!!\n\nNext"
	want := []string{" don", "'t", " ", "1", "2", "3", " YES", "!!\n\n", "Next"}
	if got := slices.Collect(splitCaseAwareBPE(text, 1, false)); !slices.Equal(got, want) {
		t.Errorf("%q splits into %q, want %q", text, got, want)
	}
}

func TestK2HorizonKeepsJoinersWithinWords(t *testing.T) {
	text := "a\u200cb q\u200dz"
	want := []string{"a\u200cb", " q\u200dz"}
	if got := slices.Collect(splitBPEWords(text, true, 3, true)); !slices.Equal(got, want) {
		t.Errorf("K2-Horizon splits %q into %q, want %q", text, got, want)
	}
}
