package serve

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func newQwen38Handler(t *testing.T, g GenerationDefaults, prompts *[]string) (http.Handler, error) {
	t.Helper()
	tpl, err := nlp.NewChatTemplate("qwen38")
	if err != nil {
		t.Fatal(err)
	}
	return New(Config{
		Model: "qwen", Context: 4096, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl, Generation: g,
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			*prompts = append(*prompts, (bytesTokenizer{}).Decode(req.Prompt))
			return &testStream{ids: (bytesTokenizer{}).Encode("ok")}, nil
		}),
	})
}

const (
	lowEffort  = "Reasoning effort is set to low."
	highEffort = "Reasoning effort is set to xhigh."
)

func TestReasoningEffortReachesTemplate(t *testing.T) {
	var prompts []string
	h, err := newQwen38Handler(t, GenerationDefaults{}, &prompts)
	if err != nil {
		t.Fatal(err)
	}
	chat := func(fields string) *http.Response {
		w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}]`+fields+`}`)
		return w.Result()
	}
	for fields, want := range map[string]string{
		``:                            highEffort,
		`,"reasoning_effort":"low"`:   lowEffort,
		`,"reasoning_effort":"xhigh"`: highEffort,
	} {
		prompts = nil
		if r := chat(fields); r.StatusCode != http.StatusOK || !strings.Contains(prompts[0], want) {
			t.Errorf("%s: %d, prompt %q, want %q", fields, r.StatusCode, prompts, want)
		}
	}
	prompts = nil
	if r := chat(`,"reasoning_effort":"medium"`); r.StatusCode != http.StatusOK || strings.Contains(prompts[0], "Reasoning effort") || !strings.HasSuffix(prompts[0], "<think>\n") {
		t.Errorf("medium: %d %q", r.StatusCode, prompts)
	}
	prompts = nil
	if r := chat(`,"reasoning_effort":"off"`); r.StatusCode != http.StatusOK || !strings.HasSuffix(prompts[0], "<think>\n\n</think>\n\n") {
		t.Errorf("off: %d %q", r.StatusCode, prompts)
	}
	for _, level := range []string{"high", "max", "minimal"} {
		w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"`+level+`"}`)
		if w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), "supported levels: low, medium, xhigh") {
			t.Errorf("%s: %d %s", level, w.Code, w.Body)
		}
	}

	// The server default reaches the template but leaves the thinking mode alone.
	prompts = nil
	h, err = newQwen38Handler(t, GenerationDefaults{ReasoningEffort: "low", EnableThinking: new(false)}, &prompts)
	if err != nil {
		t.Fatal(err)
	}
	post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"chat_template_kwargs":{"enable_thinking":true}}`)
	post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}]}`)
	if !strings.Contains(prompts[0], lowEffort) || strings.Contains(prompts[1], "Reasoning effort") || !strings.HasSuffix(prompts[1], "</think>\n\n") {
		t.Errorf("default low: %q", prompts)
	}
	if _, err := newQwen38Handler(t, GenerationDefaults{ReasoningEffort: "high"}, &prompts); err == nil || !strings.Contains(err.Error(), "supported levels") {
		t.Errorf("default high: %v", err)
	}
	// Templates without effort levels ignore them.
	if _, err := newDefaultsHandler(t, GenerationDefaults{ReasoningEffort: "high"}, staticEngine("ok")); err != nil {
		t.Errorf("qwen35 with a default level: %v", err)
	}
}
