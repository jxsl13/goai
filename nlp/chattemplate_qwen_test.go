package nlp_test

import (
	"encoding/json"
	"os"
	"slices"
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

// The goldens are the prompts that llama-server b13171 renders from the
// template in the Qwen4-35B-A3B GGUF.
func TestQwen4ChatTemplateGoldens(t *testing.T) {
	data, err := os.ReadFile("testdata/chattemplate/qwen.json")
	if err != nil {
		t.Fatal(err)
	}
	var goldens map[string]string
	if err := json.Unmarshal(data, &goldens); err != nil {
		t.Fatal(err)
	}
	tpl, err := nlp.DetectChatTemplate("<|im_start|> Conflicting thinking settings Reasoning effort is set to <function={function-name}>")
	if err != nil {
		t.Fatal(err)
	}
	if tpl.Family() != "qwen4" || !tpl.SupportsThinking() || !slices.Contains(tpl.PreservedTokens(), "<tool_call>") {
		t.Fatalf("family %q, preserved tokens %q", tpl.Family(), tpl.PreservedTokens())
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
		user,
	}
	tools := nlp.WithChatTools(json.RawMessage(`{"type":"function","function":{"name":"weather","description":"Find weather in Köln <3.","parameters":{"type":"object"}}}`))
	for name, tc := range map[string]struct {
		messages []nlp.ChatMessage
		options  []nlp.ChatRenderOption
	}{
		"default":       {messages: []nlp.ChatMessage{user}},
		"thinking":      {[]nlp.ChatMessage{system, user}, []nlp.ChatRenderOption{nlp.WithThinking(true)}},
		"no_thinking":   {[]nlp.ChatMessage{user}, []nlp.ChatRenderOption{nlp.WithThinking(false)}},
		"history_tools": {history, []nlp.ChatRenderOption{tools}},
		"effort":        {[]nlp.ChatMessage{user}, []nlp.ChatRenderOption{nlp.WithReasoningEffort("low")}},
		"forget":        {history, []nlp.ChatRenderOption{nlp.WithPreserveReasoning(false), nlp.WithThinking(false)}},
	} {
		got, err := tpl.Render(tc.messages, append(tc.options, nlp.WithGenerationPrompt())...)
		if err != nil {
			t.Errorf("%s: %v", name, err)
		} else if want := goldens["qwen4_"+name]; want == "" || got != want {
			t.Errorf("%s: rendered bytes differ\n got %q\nwant %q", name, got, want)
		}
	}
	for name, options := range map[string][]nlp.ChatRenderOption{
		"level":        {nlp.WithReasoningEffort("medium")},
		"off, but on":  {nlp.WithReasoningEffort("off"), nlp.WithThinking(true)},
		"low, but off": {nlp.WithReasoningEffort("low"), nlp.WithThinking(false)},
	} {
		if _, err := tpl.Render([]nlp.ChatMessage{user}, options...); err == nil {
			t.Errorf("%s: accepted", name)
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
