package nlp_test

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// Jinja 3.1.6 goldens from Qwen3-8B's tokenizer config, the local
// Qwen3.5-9B-Q4_K_M GGUF and Qwen3.8-27B-Q4_K_M GGUF. The 3.8 GGUF
// template matches the official Qwen3.8-27B chat_template.jinja.
func TestQwenChatTemplateGoldens(t *testing.T) {
	data, err := os.ReadFile("testdata/chattemplate/qwen.json")
	if err != nil {
		t.Fatal(err)
	}
	goldens := make(map[string]string)
	if err := json.Unmarshal(data, &goldens); err != nil {
		t.Fatal(err)
	}
	user := nlp.ChatMessage{Role: "user", Content: "  Forecast? \n"}
	system := nlp.ChatMessage{Role: "system", Content: "  Answer briefly.  "}
	reasoning, empty := " Read the observations. ", ""
	history := []nlp.ChatMessage{
		system,
		{Role: "user", Content: "Earlier?"},
		{Role: "assistant", Content: "<think>\nDiscard this inline thought\n</think>\nEarlier answer."},
		{Role: "user", Content: "Next?"},
		{
			Role: "assistant", Content: "Checking.", ReasoningContent: &reasoning,
			ToolCalls: []nlp.ChatToolCall{
				{Name: "weather", Arguments: json.RawMessage(`{"place":"Köln \u003c3","options":[true,{"z":0.00001,"a":1.0}],"cached":false,"units":null}`)},
				{Name: "clock"},
			},
		},
		{Role: "tool", Content: "  Sunny. \n"},
		{Role: "tool", Content: "  Noon.  "},
		{Role: "user", Content: "<tool_response>Followup</tool_response>"},
		{Role: "assistant", Content: "It is sunny.", ReasoningContent: &empty},
	}
	tools := nlp.WithChatTools(json.RawMessage(`{"type":"function","function":{"name":"weather","description":"Find weather in Köln <3.","parameters":{"type":"object"}}}`))
	cases := []struct {
		name     string
		messages []nlp.ChatMessage
		options  []nlp.ChatRenderOption
	}{
		{name: "default", messages: []nlp.ChatMessage{user}},
		{name: "thinking", messages: []nlp.ChatMessage{system, user}, options: []nlp.ChatRenderOption{nlp.WithThinking(true)}},
		{name: "no_thinking", messages: []nlp.ChatMessage{user}, options: []nlp.ChatRenderOption{nlp.WithThinking(false)}},
		{name: "history_tools", messages: history, options: []nlp.ChatRenderOption{tools}},
	}
	for family, markers := range map[string]string{
		"qwen3":  "<|im_start|> enable_thinking last_query_index reasoning_content",
		"qwen35": "<|im_start|> enable_thinking last_query_index reasoning_content render_content <function=",
		"qwen38": "<|im_start|> enable_thinking last_query_index reasoning_content render_content <function= resolved_reasoning_effort",
	} {
		tpl, err := nlp.ChatTemplateFromGGUF(map[string]any{"tokenizer.chat_template": markers})
		if err != nil {
			t.Fatal(err)
		}
		for _, tc := range cases {
			t.Run(family+"/"+tc.name, func(t *testing.T) {
				want, ok := goldens[family+"_"+tc.name]
				if !ok {
					t.Fatal("missing golden output")
				}
				opts := append([]nlp.ChatRenderOption{nlp.WithGenerationPrompt()}, tc.options...)
				got, err := tpl.Render(tc.messages, opts...)
				if err != nil {
					t.Fatal(err)
				}
				if got != want {
					t.Errorf("rendered bytes differ\n got %q\nwant %q", got, want)
				}
			})
		}
	}
}

func TestQwenChatTemplateRejectsUnknownThinkingFormats(t *testing.T) {
	for name, markers := range map[string]string{
		"Qwen4":   "<|im_start|> enable_thinking Conflicting thinking settings",
		"Gemma 4": "<|turn> <|channel>",
	} {
		_, err := nlp.DetectChatTemplate(markers)
		if err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s detection error = %v", name, err)
		}
	}
}
