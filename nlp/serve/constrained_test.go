package serve

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
)

// guidedEngine samples answer through the request's sampler, so the grammar
// must allow every byte of it and then the end of generation.
func guidedEngine(answer string) testEngine {
	return func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		var ids []int
		for i := 0; i <= len(answer); i++ {
			want := 0
			if i < len(answer) {
				want = int(answer[i])
			}
			logits := make([]float64, 256)
			logits[want] = 50
			logits['{'] = 40 // what a sampler restarted at a fresh object would pick
			if got := req.Sampler.Sample(logits); got != want {
				return nil, fmt.Errorf("guided token %d = %q, want %q", i, rune(got), rune(want))
			}
			ids = append(ids, want)
		}
		return &testStream{ids: ids[:len(answer)]}, nil
	}
}

// streamParts reassembles a chat stream and fails on a delta that carries
// both reasoning and content.
func streamParts(t *testing.T, body string) (reasoning, content string) {
	t.Helper()
	var r, c strings.Builder
	for line := range strings.SplitSeq(body, "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var event completionResponse
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			t.Fatal(err)
		}
		d := event.Choices[0].Delta
		if d.ReasoningContent != nil && d.Content != nil {
			t.Fatalf("delta mixes reasoning and content: %s", data)
		}
		if d.ReasoningContent != nil {
			r.WriteString(*d.ReasoningContent)
		}
		if d.Content != nil {
			c.WriteString(*d.Content)
		}
	}
	return r.String(), c.String()
}

// Constrained output cannot close a thinking block the prompt opened, so it
// stays content.
func TestStructuredOutputWithThinkingIsContent(t *testing.T) {
	const answer = `{"a":1}`
	h := newTestHandler(t, guidedEngine(answer))
	msg := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","temperature":0,"messages":[{"role":"user","content":"Hi"}],`+
		`"chat_template_kwargs":{"enable_thinking":true},"response_format":{"type":"json_object"}}`)).Choices[0].Message
	if msg.Content == nil || *msg.Content != answer || msg.ReasoningContent != nil {
		t.Fatalf("structured reply with thinking: %+v", msg)
	}
	// A continued thought cannot be constrained.
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"Plan"}],`+
		`"chat_template_kwargs":{"enable_thinking":true},"response_format":{"type":"json_object"}}`)
	if w.Code != 400 {
		t.Fatalf("constrained reasoning continuation: %d %s", w.Code, w.Body)
	}
}

// The grammar starts after a continued assistant message, so the assembled
// reply is one valid object, and a prefill the grammar refuses is an error.
func TestStructuredOutputContinuesPrefill(t *testing.T) {
	h := newTestHandler(t, guidedEngine(`"a":1}`))
	request := func(prefill string) string {
		return `{"model":"qwen","temperature":0,"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":` + prefill + `}],"response_format":{"type":"json_object"}}`
	}
	w := post(h, "/v1/chat/completions", request(`"{"`))
	if msg := decodeReply(t, w).Choices[0].Message; msg.Content == nil || *msg.Content != `{"a":1}` {
		t.Fatalf("continued object: %s", w.Body)
	}
	if w := post(h, "/v1/chat/completions", request(`"no json"`)); w.Code != 400 || !strings.Contains(w.Body.String(), "prefix") {
		t.Fatalf("prefill outside the grammar: %d %s", w.Code, w.Body)
	}
}

// Streamed replies with tools send reasoning and content in separate deltas.
func TestToolStreamSeparatesReasoning(t *testing.T) {
	h := newTestHandler(t, thinkingEngine(t, "<think>\nPlan.\n</think>\n\nNo tool needed.", nil))
	w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"}],"stream":true,`+
		`"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}`)
	if reasoning, content := streamParts(t, w.Body.String()); reasoning != "Plan.\n" || content != "No tool needed." {
		t.Fatalf("tool stream reasoning %q content %q:\n%s", reasoning, content, w.Body)
	}
}

// With reasoning_format none a continued thought stays in the content, once.
func TestPrefilledThoughtWithReasoningFormatNone(t *testing.T) {
	var prompts []string
	h := newTestHandler(t, thinkingEngine(t, " it.\n</think>\n\nHello!", &prompts))
	body := `{"model":"qwen","messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"Plan"}],` +
		`"chat_template_kwargs":{"enable_thinking":true},"reasoning_format":"none"`
	msg := decodeReply(t, post(h, "/v1/chat/completions", body+"}")).Choices[0].Message
	if msg.ReasoningContent != nil || msg.Content == nil || *msg.Content != "<think>\nPlan it.\n</think>\n\nHello!" {
		t.Fatalf("non-stream: %+v %q", msg, derefString(msg.Content))
	}
	// Streamed continuations carry only the new text.
	if reasoning, content := streamParts(t, post(h, "/v1/chat/completions", body+`,"stream":true}`).Body.String()); reasoning != "" || content != " it.\n</think>\n\nHello!" {
		t.Fatalf("stream reasoning %q content %q", reasoning, content)
	}
}
