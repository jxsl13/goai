package serve

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// promptCounter records the prompt length and refuses to generate.
type promptCounter struct{ tokens int }

func (e *promptCounter) Submit(_ context.Context, r gpu.BatchRequest) (Stream, error) {
	e.tokens = len(r.Prompt)
	return nil, gpu.ErrBatchQueueFull
}

func TestRequestBodyFitsContext(t *testing.T) {
	const window = 262144
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	engine := new(promptCounter)
	h, err := New(Config{Model: "qwen", Context: window, Vocabulary: 300000, EOS: []int{0},
		Tokenizer: bytesTokenizer{}, Template: tpl, Engine: engine})
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int, window-32)
	for i := range ids {
		ids[i] = 248000
	}
	body, err := json.Marshal(map[string]any{"model": "qwen", "prompt": ids, "max_tokens": 8})
	if err != nil {
		t.Fatal(err)
	}
	if len(body) < 1<<20 {
		t.Fatalf("the prompt has only %d bytes", len(body))
	}
	if w := post(h, "/v1/completions", string(body)); engine.tokens != len(ids) {
		t.Fatalf("status %d, %d prompt tokens reached the engine: %.200s", w.Code, engine.tokens, w.Body)
	}
	// Escaped text takes six bytes per character.
	text := strings.Repeat(`\u0061`, window-200)
	if w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"`+text+`"}],"max_tokens":8}`); engine.tokens < window-200 {
		t.Fatalf("status %d, %d chat tokens reached the engine: %.200s", w.Code, engine.tokens, w.Body)
	}
	limit := (&server{cfg: Config{Context: window}}).textRequestBytes()
	for _, path := range []string{"/v1/completions", "/v1/chat/completions"} {
		w := post(h, path, `{"prompt":"`+strings.Repeat("a", int(limit))+`"}`)
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "too large") {
			t.Errorf("%s: oversized body returned %d: %.200s", path, w.Code, w.Body)
		}
	}
}

func TestRequestBodyLimit(t *testing.T) {
	for _, tc := range []struct {
		context int
		want    int64
	}{
		{2, 1<<20 + 64},
		{40960, 1<<20 + 40960*32},
		{math.MaxInt, math.MaxInt64 - 31},
	} {
		got := (&server{cfg: Config{Context: tc.context}}).textRequestBytes()
		if got > tc.want || got < tc.want-32 {
			t.Errorf("context %d: limit %d, want %d", tc.context, got, tc.want)
		}
	}
}
