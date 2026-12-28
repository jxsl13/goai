package serve

import (
	"strings"
	"testing"
)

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
		if reasoning, content := streamParts(t, post(h, "/v1/chat/completions", strings.Replace(body, "{", `{"stream":true,`, 1)).Body.String()); reasoning != "" || content != raw {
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

func TestSkipChatParsingConstrainedPrefill(t *testing.T) {
	h, err := newDefaultsHandler(t, GenerationDefaults{SkipChatParsing: true}, guidedEngine(`"a":1}`))
	if err != nil {
		t.Fatal(err)
	}
	request := func(field string) string {
		return `{"model":"qwen","temperature":0,"messages":[{"role":"user","content":"Hi"},{"role":"assistant",` + field + `}],"chat_template_kwargs":{"enable_thinking":true},"response_format":{"type":"json_object"}}`
	}
	w := post(h, "/v1/chat/completions", request(`"reasoning_content":"Plan"`))
	if w.Code != 400 || !strings.Contains(w.Body.String(), "constrained output cannot continue") {
		t.Fatalf("constrained thought: %d %s", w.Code, w.Body)
	}
	msg := decodeReply(t, post(h, "/v1/chat/completions", request(`"content":"{"`))).Choices[0].Message
	if msg.Content == nil || *msg.Content != `{"a":1}` || msg.ReasoningContent != nil {
		t.Fatalf("continued content: %+v", msg)
	}
}
