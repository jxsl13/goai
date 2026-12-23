package nlp_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// llama-server passes reasoning_effort to the Qwen3.8 template and maps
// "none" to enable_thinking false; it refuses levels the template does not
// list, with or without thinking.
func TestQwen38ReasoningEffortMatchesLlamaServer(t *testing.T) {
	var golden struct {
		Cases []struct {
			Name, Effort string
			ThinkingOff  bool
			Tools        []json.RawMessage
			Messages     []nlp.ChatMessage
			Prompt       string
			Error        int
		}
	}
	data, err := os.ReadFile("testdata/chattemplate/qwen38_effort.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	tpl, err := nlp.NewChatTemplate("qwen38")
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range golden.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			opts := []nlp.ChatRenderOption{nlp.WithGenerationPrompt(), nlp.WithChatTools(tc.Tools...)}
			if tc.Effort == "none" || tc.ThinkingOff {
				opts = append(opts, nlp.WithThinking(false))
			}
			if tc.Effort != "" && tc.Effort != "none" {
				opts = append(opts, nlp.WithReasoningEffort(tc.Effort))
			}
			got, err := tpl.Render(tc.Messages, opts...)
			if tc.Error != 0 {
				if err == nil {
					t.Fatalf("rendered %q, llama-server refused it", got)
				}
				return
			}
			if err != nil || got != tc.Prompt {
				t.Fatalf("%v\n got %q\nwant %q", err, got, tc.Prompt)
			}
		})
	}
	// Families without effort levels ignore the option, as their Jinja does.
	qwen3, _ := nlp.NewChatTemplate("qwen3")
	messages := []nlp.ChatMessage{{Role: "user", Content: "Hi"}}
	plain, _ := qwen3.Render(messages, nlp.WithGenerationPrompt())
	if got, err := qwen3.Render(messages, nlp.WithGenerationPrompt(), nlp.WithReasoningEffort("max")); err != nil || got != plain {
		t.Fatalf("qwen3 with an effort level: %q, %v", got, err)
	}
}
