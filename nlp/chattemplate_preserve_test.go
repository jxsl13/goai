package nlp_test

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// llama-server's preserve_reasoning keeps or drops assistant reasoning before
// the last user message; without the option each template keeps its default.
func TestPreserveReasoningMatchesLlamaServer(t *testing.T) {
	var golden struct {
		Cases []struct {
			Name, Family, Prompt string
			Preserve             bool
			Messages             []nlp.ChatMessage
		}
	}
	data, err := os.ReadFile("testdata/chattemplate/preserve_reasoning.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.Cases) != 18 {
		t.Fatalf("%d golden cases", len(golden.Cases))
	}
	for _, tc := range golden.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			tpl, err := nlp.NewChatTemplate(tc.Family)
			if err != nil {
				t.Fatal(err)
			}
			got, err := tpl.Render(tc.Messages, nlp.WithGenerationPrompt(), nlp.WithPreserveReasoning(tc.Preserve))
			if err != nil || got != tc.Prompt {
				t.Fatalf("%v\n got %q\nwant %q", err, got, tc.Prompt)
			}
			// The template default: Qwen3.8 preserves, Granite 4.2 drops.
			if tc.Preserve == (tc.Family == "qwen38") {
				if def, err := tpl.Render(tc.Messages, nlp.WithGenerationPrompt()); err != nil || def != tc.Prompt {
					t.Fatalf("template default: %v\n got %q\nwant %q", err, def, tc.Prompt)
				}
			}
			if strings.Contains(got, "Think one.") != tc.Preserve && strings.Contains(tc.Name, "reasoning_field") {
				t.Fatalf("history reasoning kept=%v, want %v", !tc.Preserve, tc.Preserve)
			}
		})
	}
}
