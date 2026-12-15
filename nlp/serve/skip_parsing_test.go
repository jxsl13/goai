package serve

import (
	"encoding/json"
	"strings"
	"testing"
)

// rawStream reassembles a chat stream's reasoning and content deltas.
func rawStream(t *testing.T, body string) (reasoning, content string) {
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
		if d := event.Choices[0].Delta; d != nil {
			r.WriteString(derefString(d.ReasoningContent))
			c.WriteString(derefString(d.Content))
		}
	}
	return r.String(), c.String()
}

// With SkipChatParsing the reply is the raw model output, as llama-server's
// --skip-chat-parsing returns it: the prompt still declares the tools and
// opens thinking, but nothing is split or parsed and the prompt's opening
// tag is not restored.
func TestSkipChatParsing(t *testing.T) {
	const raw = "Plan.\n</think>\n\n<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
	var prompts []string
	h, err := newDefaultsHandler(t, GenerationDefaults{SkipChatParsing: true}, thinkingEngine(t, raw, &prompts))
	if err != nil {
		t.Fatal(err)
	}
	const tools = `"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`
	for _, format := range []string{"", `"reasoning_format":"auto",`, `"reasoning_format":"none",`} {
		body := `{"model":"qwen","messages":[{"role":"user","content":"Weather?"}],"chat_template_kwargs":{"enable_thinking":true},` + format + tools + `}`
		choice := decodeReply(t, post(h, "/v1/chat/completions", body)).Choices[0]
		if *choice.FinishReason != "stop" || choice.Message.Content == nil || *choice.Message.Content != raw ||
			choice.Message.ReasoningContent != nil || len(choice.Message.ToolCalls) != 0 {
			t.Fatalf("%s: %+v", format, choice.Message)
		}
		if reasoning, content := rawStream(t, post(h, "/v1/chat/completions", strings.Replace(body, "{", `{"stream":true,`, 1)).Body.String()); reasoning != "" || content != raw {
			t.Fatalf("%s stream: reasoning %q content %q", format, reasoning, content)
		}
	}
	if last := prompts[len(prompts)-1]; !strings.Contains(last, "<tools>") || !strings.HasSuffix(last, "<think>\n") {
		t.Fatalf("prompt lost the tools or the thinking opener: %q", last)
	}
	// A continued thought is not echoed into reasoning_content.
	msg := decodeReply(t, post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"Hi"},{"role":"assistant","reasoning_content":"Plan"}],"chat_template_kwargs":{"enable_thinking":true}}`)).Choices[0].Message
	if msg.ReasoningContent != nil || *msg.Content != raw {
		t.Fatalf("continued thought: %+v", msg)
	}
}
