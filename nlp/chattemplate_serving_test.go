package nlp_test

import (
	"encoding/json"
	"os"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// The pinned source revisions and expected prompts were rendered with Python
// Jinja2's immutable sandbox using the whitespace settings from Transformers.
func TestServingChatTemplatesMatchJinja2(t *testing.T) {
	var golden struct {
		Messages [][]nlp.ChatMessage
		Models   []struct {
			Repo, Revision, Source, Family string
			Renders                        []string
		}
	}
	data, err := os.ReadFile("testdata/chattemplate/serving.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	for _, model := range golden.Models {
		t.Run(model.Repo, func(t *testing.T) {
			detected, err := nlp.DetectChatTemplate(model.Source)
			if model.Family == "granite" {
				if err != nil || detected.Family() != model.Family {
					t.Fatalf("auto-detection = %v, %v at %s", detected, err, model.Revision)
				}
			} else if err == nil {
				t.Fatalf("auto-detection selected %s for the explicit-only %s family", detected.Family(), model.Family)
			}
			template, err := nlp.NewChatTemplate(model.Family)
			if err != nil {
				t.Fatal(err)
			}
			for i, messages := range golden.Messages {
				plain, err := template.Render(messages)
				if err != nil || plain != model.Renders[2*i] {
					t.Errorf("conversation %d = %q, %v, want %q", i, plain, err, model.Renders[2*i])
				}
				prompt, err := template.Render(messages, nlp.WithGenerationPrompt())
				if err != nil || prompt != model.Renders[2*i+1] {
					t.Errorf("generation prompt %d = %q, %v, want %q", i, prompt, err, model.Renders[2*i+1])
				}
			}
		})
	}
}
