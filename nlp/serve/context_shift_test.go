package serve

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// TestContextShiftRequests checks the output budget and the n_keep and
// n_discard resolution with and without Config.ContextShift.
func TestContextShiftRequests(t *testing.T) {
	var seen gpu.BatchRequest
	engine := testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		seen = req
		return &testStream{ids: []int{97}}, nil
	})
	handler := func(shift bool, bos *int, g GenerationDefaults) http.Handler {
		tpl, err := nlp.NewChatTemplate("qwen35")
		if err != nil {
			t.Fatal(err)
		}
		h, err := New(Config{Model: "qwen", Context: 64, Vocabulary: 256, EOS: []int{0}, BOS: bos,
			Tokenizer: bytesTokenizer{}, Template: tpl, Engine: engine, Generation: g, ContextShift: shift})
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	// "abc" is three byte tokens; the context leaves 61 for output.
	off := handler(false, nil, GenerationDefaults{MaxTokens: -1})
	if w := post(off, "/v1/completions", `{"model":"qwen","prompt":"abc","max_tokens":100}`); w.Code != http.StatusBadRequest {
		t.Errorf("unshifted max_tokens past the context: %d", w.Code)
	}
	seen = gpu.BatchRequest{}
	post(off, "/v1/completions", `{"model":"qwen","prompt":"abc","n_keep":4}`)
	if seen.MaxNew != 61 || seen.ContextShift != nil {
		t.Errorf("unshifted: MaxNew %d, shift %v", seen.MaxNew, seen.ContextShift)
	}
	bos := 1
	on := handler(true, &bos, GenerationDefaults{Keep: 2})
	for _, c := range []struct {
		body          string
		max           int
		keep, discard int
	}{
		{`{"model":"qwen","prompt":"abc","max_tokens":100}`, 100, 3, 0},          // default keep 2 + BOS
		{`{"model":"qwen","prompt":"abc"}`, 256, 3, 0},                           // the default budget is not capped
		{`{"model":"qwen","prompt":"abc","n_keep":-1,"n_discard":7}`, 256, 5, 7}, // the 4-token prompt (BOS included) + 1, as llama-server
		{`{"model":"qwen","prompt":"abc","n_keep":0}`, 256, 1, 0},
	} {
		seen = gpu.BatchRequest{}
		if w := post(on, "/v1/completions", c.body); w.Code != http.StatusOK {
			t.Fatalf("%s: %d %s", c.body, w.Code, w.Body)
		}
		if seen.MaxNew != c.max || seen.ContextShift == nil || *seen.ContextShift != (gpu.ContextShift{Keep: c.keep, Discard: c.discard}) {
			t.Errorf("%s: MaxNew %d, shift %+v", c.body, seen.MaxNew, seen.ContextShift)
		}
	}
	for _, body := range []string{`{"model":"qwen","prompt":"abc","n_keep":-2}`, `{"model":"qwen","prompt":"abc","n_discard":-1}`} {
		if w := post(on, "/v1/completions", body); w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "n_keep") {
			t.Errorf("%s: %d %s", body, w.Code, w.Body)
		}
	}
	unlimited := handler(true, nil, GenerationDefaults{MaxTokens: -1})
	post(unlimited, "/v1/completions", `{"model":"qwen","prompt":"abc"}`)
	if seen.MaxNew < 1<<30 || seen.ContextShift.Keep != 0 {
		t.Errorf("max tokens -1 under a shift: MaxNew %d, shift %+v", seen.MaxNew, seen.ContextShift)
	}
}
