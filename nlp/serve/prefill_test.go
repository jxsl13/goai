package serve

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"
)

// llama-server continues a final assistant message by default. A
// non-streamed reply repeats the prefilled text; streamed deltas carry only
// the continuation.
func TestAssistantPrefill(t *testing.T) {
	const user = `{"role":"user","content":"Count"}`
	var prompts []string
	h := newTestHandler(t, thinkingEngine(t, " four", &prompts))
	reply := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","messages":[`+user+`,{"role":"assistant","content":"one, two, three,"}]}`))
	if *reply.Choices[0].Message.Content != "one, two, three, four" ||
		!strings.HasSuffix(prompts[0], "<|im_start|>assistant\n<think>\n\n</think>\n\none, two, three,") {
		t.Fatalf("prefill: prompt %q reply %+v", prompts[0], reply.Choices[0].Message)
	}

	w := post(h, "/v1/chat/completions", `{"model":"qwen","stream":true,"messages":[`+user+`,{"role":"assistant","content":"one, two, three,"}]}`)
	var streamed strings.Builder
	for line := range strings.SplitSeq(w.Body.String(), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var event completionResponse
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatal(err)
		}
		if d := event.Choices[0].Delta; d != nil && d.Content != nil {
			streamed.WriteString(*d.Content)
		}
	}
	if streamed.String() != " four" {
		t.Fatalf("streamed prefill %q: %s", streamed.String(), w.Body)
	}

	// An explicit false is no opt-out, as in llama-server.
	prompts = nil
	post(h, "/v1/chat/completions", `{"model":"qwen","messages":[`+user+`,{"role":"assistant","content":"one,"}],"continue_final_message":false}`)
	if !strings.HasSuffix(prompts[0], "one,") {
		t.Fatalf("continue_final_message false: %q", prompts[0])
	}

	// Continuing a thought: the reply's leading space is kept as reasoning.
	h = newTestHandler(t, thinkingEngine(t, " then greet.\n</think>\n\nHello!", &prompts))
	prompts = nil
	msg := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","messages":[`+user+`,{"role":"assistant","content":"","reasoning_content":"Plan"}]}`)).Choices[0].Message
	if !strings.HasSuffix(prompts[0], "<|im_start|>assistant\n<think>\nPlan") || *msg.ReasoningContent != "Plan then greet.\n" || *msg.Content != "Hello!" {
		t.Fatalf("thought continuation: prompt %q reply %+v", prompts[0], msg)
	}

	prompts = nil
	post(h, "/v1/chat/completions", `{"model":"qwen","messages":[`+user+`],"add_generation_prompt":false}`)
	if !strings.HasSuffix(prompts[0], "<|im_start|>user\nCount<|im_end|>\n") {
		t.Fatalf("add_generation_prompt false: %q", prompts[0])
	}

	for body, want := range map[string]string{
		`{"model":"qwen","messages":[` + user + `,{"role":"assistant","content":"a"},{"role":"assistant","content":"b"}]}`: "2 or more assistant messages",
		`{"model":"qwen","messages":[` + user + `,{"role":"assistant","content":"a"}],"continue_final_message":true}`:      "both add_generation_prompt and continue_final_message",
		`{"model":"qwen","messages":[` + user + `],"continue_final_message":true,"add_generation_prompt":false}`:           "final assistant message",
		`{"model":"qwen","prompt":"x","add_generation_prompt":false}`:                                                      "chat parameters",
	} {
		path := "/v1/chat/completions"
		if strings.Contains(body, `"prompt"`) {
			path = "/v1/completions"
		}
		if w := post(h, path, body); w.Code != http.StatusBadRequest || !strings.Contains(w.Body.String(), want) {
			t.Errorf("%s: %d %s, want %q", body, w.Code, w.Body, want)
		}
	}
}

func TestNoAssistantPrefill(t *testing.T) {
	var prompts []string
	h, err := newDefaultsHandler(t, GenerationDefaults{NoAssistantPrefill: true}, thinkingEngine(t, "ok", &prompts))
	if err != nil {
		t.Fatal(err)
	}
	const messages = `"messages":[{"role":"user","content":"Count"},{"role":"assistant","content":"one,"}]`
	decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen",`+messages+`}`))
	if !strings.HasSuffix(prompts[0], "one,<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") {
		t.Fatalf("--no-prefill-assistant: %q", prompts[0])
	}
	// A request can still ask for the continuation.
	decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen",`+messages+`,"continue_final_message":true,"add_generation_prompt":false}`))
	if !strings.HasSuffix(prompts[1], "one,") {
		t.Fatalf("explicit continuation: %q", prompts[1])
	}
}
