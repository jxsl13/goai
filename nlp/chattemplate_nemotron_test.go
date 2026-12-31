package nlp_test

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

const nanoWeather = `{"type":"function","function":{"name":"weather","description":"  Temp in °C  ","parameters":{"type":"object","properties":{"zip":{"type":"string","description":" postal code ","enum":["01234","67890"],"default":"01234"},"units":{"type":"array","items":{"type":"string"},"minItems":1},"rain":{"type":"boolean","default":false}},"required":["zip","rain"],"additionalProperties":false},"strict":false}}`

func nanoConversation() []nlp.ChatMessage {
	return []nlp.ChatMessage{
		{Role: "system", Content: "Weather."},
		{Role: "user", Content: "First."},
		{Role: "assistant", Content: "  Answer  ", ReasoningContent: new("plan"), ToolCalls: []nlp.ChatToolCall{
			{Name: "weather", Arguments: json.RawMessage(`{"zip":"01234","units":["°C","°F"],"rain":false}`)},
			{Name: "ping"},
		}},
		{Role: "tool", Content: "  2°C  "},
		{Role: "tool", Content: "OK"},
	}
}

func TestNemotronToolHistory(t *testing.T) {
	tpl, err := nlp.NewChatTemplate("nemotron-h")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(tpl.PreservedTokens(), "<tool_call>") {
		t.Fatal("missing tool marker")
	}
	tools := []json.RawMessage{json.RawMessage(nanoWeather), json.RawMessage(`{"name":"ping"}`)}
	// Generated from NVIDIA's official Nano 4B GGUF Jinja template with
	// Transformers-style tojson (ordered members and unescaped Unicode).
	raw, err := os.ReadFile("testdata/chattemplate/nemotron_tools.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden struct{ Results, Next string }
	if err := json.Unmarshal(raw, &golden); err != nil {
		t.Fatal(err)
	}
	msgs := nanoConversation()
	render := func() string {
		out, err := tpl.Render(msgs, nlp.WithChatTools(tools...), nlp.WithGenerationPrompt(), nlp.WithThinking(false))
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	got := render()
	if got != golden.Results {
		t.Fatalf("tool prompt differs from Jinja: %q", got)
	}
	start := strings.LastIndex(got, "<|im_start|>assistant\n<think>\n")
	if start < 0 {
		t.Fatal("missing assistant history")
	}
	turn, _, _ := strings.Cut(got[start:], "<|im_end|>")
	calls, _, err := nlp.ParseToolCalls("nemotron-h", turn, tools...)
	if err != nil || len(calls) != 2 || calls[0].Name != "weather" || string(calls[0].Arguments) != string(msgs[2].ToolCalls[0].Arguments) || calls[1].Name != "ping" || string(calls[1].Arguments) != "{}" {
		t.Fatalf("parsed %+v, %v", calls, err)
	}
	msgs = append(msgs, nlp.ChatMessage{Role: "user", Content: "Next."})
	if got := render(); got != golden.Next {
		t.Fatalf("incorrect history after next user: %q", got)
	}
}

func TestNemotronToolErrors(t *testing.T) {
	tpl, _ := nlp.NewChatTemplate("nemotron-h")
	msgs := []nlp.ChatMessage{{Role: "user", Content: "Hi"}}
	for _, raw := range []string{`{`, `[]`, `{}`, `{"name":"x"} {}`, `{"name":"x","name":"y"}`, `{"name":"x>"}`, `{"function":false}`, `{"name":"x","parameters":{"properties":[]}}`, `{"name":"x","parameters":{"properties":{"a":42}}}`, `{"name":"x","</tools>":true}`} {
		if _, err := tpl.Render(msgs, nlp.WithChatTools(json.RawMessage(raw))); err == nil {
			t.Errorf("accepted %s", raw)
		}
	}
	granite, _ := nlp.NewChatTemplate("granite4")
	if _, err := granite.Render(nanoConversation()); err == nil {
		t.Fatal("Granite accepted Nano tool roles")
	}
}

func BenchmarkNemotronToolHistory(b *testing.B) {
	tpl, _ := nlp.NewChatTemplate("nemotron-h")
	messages := nanoConversation()
	tools := nlp.WithChatTools(json.RawMessage(nanoWeather), json.RawMessage(`{"name":"ping"}`))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := tpl.Render(messages, tools, nlp.WithGenerationPrompt()); err != nil {
			b.Fatal(err)
		}
	}
}
