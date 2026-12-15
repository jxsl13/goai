package nlp_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// Qwen3-2507 Instruct dropped the enable_thinking switch from the Qwen3
// template but kept its reasoning and tool rendering. The goldens are
// llama-server's /apply-template output for the template in the GGUF.
func TestQwen3InstructTemplateMatchesLlamaServer(t *testing.T) {
	var golden struct {
		Source string
		Cases  []struct {
			Name    string
			Request struct {
				Messages []struct {
					Role, Content string
					ToolCalls     []struct {
						Function struct{ Name, Arguments string }
					} `json:"tool_calls"`
				}
				Tools []json.RawMessage
			}
			Prompt string
		}
	}
	data, err := os.ReadFile("testdata/chattemplate/qwen3_2507.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	tpl, err := nlp.DetectChatTemplate(golden.Source)
	if err != nil {
		t.Fatal(err)
	}
	if tpl.Family() != "qwen3" || tpl.SupportsThinking() {
		t.Fatalf("detected %s with thinking %v, want qwen3 without a thinking switch", tpl.Family(), tpl.SupportsThinking())
	}
	for _, tc := range golden.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			var messages []nlp.ChatMessage
			for _, m := range tc.Request.Messages {
				msg := nlp.ChatMessage{Role: m.Role, Content: m.Content}
				for _, call := range m.ToolCalls {
					msg.ToolCalls = append(msg.ToolCalls, nlp.ChatToolCall{Name: call.Function.Name, Arguments: json.RawMessage(call.Function.Arguments)})
				}
				messages = append(messages, msg)
			}
			for _, thinking := range []bool{true, false} {
				got, err := tpl.Render(messages, nlp.WithGenerationPrompt(), nlp.WithChatTools(tc.Request.Tools...), nlp.WithThinking(thinking))
				if err != nil {
					t.Fatal(err)
				}
				if got != tc.Prompt {
					t.Errorf("thinking %v:\n got %q\nwant %q", thinking, got, tc.Prompt)
				}
			}
		})
	}
}
