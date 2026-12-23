package serve

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestStripLineNumbers(t *testing.T) {
	for _, tc := range []struct{ name, text, want string }{
		{"cat -n", "Look:\n     9\tfunc f() {\n    10\t\treturn\n    11\t}\ndone", "func f() {\n\treturn\n}\n"},
		{"arrow", "  1→a\n  2→\n  3→  b", "a\n\n  b\n"},
		{"grep", "7:a\n8:  b\n9:c\n", "a\n  b\nc\n"},
		{"bar with a space", "1 | a\n2 |   b\n3 |\n4 | c\n", "a\n  b\n\nc\n"},
		{"colon with a space", "1: a\r\n2:   b\r\n3: c\r\n", "a\n  b\nc\n"},
		{"two files", "1\ta\n2\tb\n3\tc\n1\td\n2\te\n3\tf\n", "a\nb\nc\nd\ne\nf\n"},
		{"too short", "1\ta\n2\tb\nx\n", ""},
		{"gaps", "1\ta\n3\tb\n5\tc\n", ""},
		{"mixed marks", "1\ta\n2:b\n3\tc\n", ""},
		{"list", "1. a\n2. b\n3. c\n", ""},
		{"long digits", "12345678\ta\n12345679\tb\n12345680\tc\n", ""},
		{"plain", "nothing here\n", ""},
		{"empty", "", ""},
	} {
		if got := stripLineNumbers(tc.text); got != tc.want {
			t.Errorf("%s: %q, want %q", tc.name, got, tc.want)
		}
	}
}

// Chat and text prompts with a numbered file offer its plain text.
func TestRequestsOfferNumberedFiles(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("chatml")
	if err != nil {
		t.Fatal(err)
	}
	var seen gpu.BatchRequest
	h, err := New(Config{Model: "m", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl,
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req
			return &testStream{ids: []int{97}}, nil
		}), Generation: GenerationDefaults{MaxTokens: 4}})
	if err != nil {
		t.Fatal(err)
	}
	file, err := json.Marshal("Fix this:\n1\tone\n2\ttwo\n3\tthree\n")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct{ path, body, want string }{
		{"/v1/chat/completions", `"messages":[{"role":"user","content":` + string(file) + `}]`, "one\ntwo\nthree\n"},
		{"/v1/completions", `"prompt":` + string(file), "one\ntwo\nthree\n"},
		{"/v1/completions", `"prompt":"no file"`, ""},
		{"/v1/completions", `"prompt":[1,2,3]`, ""},
	} {
		seen = gpu.BatchRequest{}
		if w := post(h, tc.path, `{"model":"m",`+tc.body+`}`); w.Code != http.StatusOK {
			t.Fatalf("%d %s", w.Code, w.Body)
		}
		got := ""
		if seen.LookupText != nil {
			got = bytesTokenizer{}.Decode(seen.LookupText())
		}
		if got != tc.want {
			t.Errorf("%s %s: offered %q, want %q", tc.path, tc.body, got, tc.want)
		}
	}
}

func BenchmarkStripLineNumbers(b *testing.B) {
	plain := strings.Repeat("\tif err != nil { return err }\n", 8000)
	b.SetBytes(int64(len(plain)))
	for b.Loop() {
		stripLineNumbers(plain)
	}
}
