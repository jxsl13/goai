package nlp_test

import (
	"encoding/json"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
)

// The expected prompts were rendered from the chat templates stored in the pinned
// GGUF revisions with Python Jinja2's immutable sandbox, using the whitespace
// settings from Transformers.
func TestHunyuanChatTemplatesMatchJinja2(t *testing.T) {
	var golden struct {
		Messages [][]nlp.ChatMessage
		Models   []struct {
			Repo, Revision, Source, Family string
			Renders                        []string
		}
	}
	data, err := os.ReadFile("testdata/chattemplate/hunyuan.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &golden); err != nil {
		t.Fatal(err)
	}
	if len(golden.Models) < 3 {
		t.Fatalf("golden file has %d models, want at least 3", len(golden.Models))
	}
	for _, model := range golden.Models {
		t.Run(model.Repo, func(t *testing.T) {
			template, err := nlp.ChatTemplateFromGGUF(map[string]any{"tokenizer.chat_template": model.Source})
			if err != nil || template.Family() != model.Family {
				t.Fatalf("detection = %v, %v; want %s at %s", template, err, model.Family, model.Revision)
			}
			if len(model.Renders) != 2*len(golden.Messages) {
				t.Fatalf("%d renders for %d conversations", len(model.Renders), len(golden.Messages))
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
				for _, marker := range template.SpecialTokens() {
					plain = strings.ReplaceAll(plain, marker, "")
				}
				for _, m := range messages {
					plain = strings.Replace(plain, m.Content, "", 1)
				}
				if plain != "" {
					t.Errorf("conversation %d leaves %q outside SpecialTokens and message content", i, plain)
				}
			}
		})
	}
}

func TestHunyuanChatTemplateOptions(t *testing.T) {
	messages := []nlp.ChatMessage{{Role: "user", Content: "Hi"}}
	for family, want := range map[string]string{
		"hunyuan-dense": "<｜hy_User｜>Hi<｜hy_Assistant｜>",
		"hunyuan-moe":   "Hi<|extra_0|>",
	} {
		template, err := nlp.NewChatTemplate(family)
		if err != nil {
			t.Fatal(err)
		}
		if got, err := template.Render(messages, nlp.WithGenerationPrompt(), nlp.WithoutBOS()); err != nil || got != want {
			t.Errorf("%s without BOS = %q, %v, want %q", family, got, err, want)
		}
		if _, err := template.Render(messages, nlp.WithChatTools(json.RawMessage(`{}`))); err == nil {
			t.Errorf("%s accepted tool declarations", family)
		}
		if _, err := template.Render([]nlp.ChatMessage{{Role: "user", Content: "a"}, {Role: "system", Content: "b"}}); err == nil {
			t.Errorf("%s accepted a system message after the first turn", family)
		}
	}
}
